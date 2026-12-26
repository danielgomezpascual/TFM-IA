"""
Decidir si un peldaño se queda (reglas 3 y 4 del plan), con las notas por pliegues de 🔵 train + 🟡 dev.

Motivo para cambiar: que cambie cómo se decide si un peldaño mejora o empeora.

En sencillo, comparando el peldaño nuevo con el que había (los dos han examinado los MISMOS clips):
    1. ¿Mejora en las ausencias? Se mira la AUC de las 🟩 absz frente a todo el 💤, sorteando pacientes (comparación
       por parejas, deteccion/comparacion.py). Mejora si el intervalo de la diferencia queda entero por encima de 0, o
       si mejoran al menos 8 de los 12 pacientes con ausencias (la AUC de SUS ausencias frente a todo el 💤).
    2. ¿Empeora algún tipo? En cada tipo con al menos 3 pacientes, el límite inferior de la diferencia tiene que
       quedar por encima de −X (X sale de las semillas del peldaño base: lo que varía "por azar").
    Se queda si 1 y no 2.
"""

import math

import numpy as np
import pandas as pd

from tfm_comun.deteccion.comparacion import comparar_pareado, juntar_notas
from tfm_comun.deteccion.escalera.parametros import (MINIMO_PACIENTES_REGLA, PACIENTES_MEJORAN, TIPO_OBJETIVO,
                                                     VECES_VARIACION, X_MINIMO)
from tfm_comun.deteccion.metricas import auc


def _del_tipo(notas, tipo):
    """Las notas de los ⚡ de un tipo y TODO el 💤."""
    return notas[(notas.clase == 'interictal') | ((notas.clase == 'ictal') & (notas.tipo == tipo))]


def auc_tipos(notas):
    """AUC de cada tipo de crisis frente a todo el 💤, con sus pacientes: DataFrame (tipo -> pacientes, AUC)."""
    filas = {}
    for tipo, ictal in notas[notas.clase == 'ictal'].groupby('tipo'):
        d = _del_tipo(notas, tipo)
        filas[tipo] = {'pacientes': ictal.patient.nunique(), 'AUC': auc(d.nota, d.clase == 'ictal')}
    return pd.DataFrame(filas).T.astype({'pacientes': int, 'AUC': float})


def x_por_tipo(notas_semillas):
    """X de cada tipo: el mayor de X_MINIMO y VECES_VARIACION × (máxima − mínima AUC entre semillas del peldaño base)."""
    aucs = pd.concat({s: auc_tipos(n).AUC for s, n in notas_semillas.items()}, axis=1)
    variacion = aucs.max(axis=1) - aucs.min(axis=1)
    return pd.DataFrame({'variación entre semillas': variacion,
                         'X': np.maximum(X_MINIMO, VECES_VARIACION * variacion)})


def por_paciente_objetivo(notas_base, notas_nuevo, tipo=TIPO_OBJETIVO):
    """Una fila por paciente con crisis del tipo objetivo: AUC de SUS crisis frente a todo el 💤, en cada peldaño."""
    filas = {}
    for nombre, notas in [('base', notas_base), ('nuevo', notas_nuevo)]:
        inter = notas[notas.clase == 'interictal']
        for paciente, ictal in notas[(notas.clase == 'ictal') & (notas.tipo == tipo)].groupby('patient'):
            d = pd.concat([ictal, inter])
            filas.setdefault(paciente, {'crisis': ictal.crisis_id.nunique()})[f'AUC {nombre}'] = auc(d.nota, d.clase == 'ictal')
    t = pd.DataFrame(filas).T
    if t.empty:
        return t
    t = t.astype({'crisis': int, 'AUC base': float, 'AUC nuevo': float})
    t['diferencia'] = t['AUC nuevo'] - t['AUC base']
    t['mejora'] = t.diferencia > 0
    return t.sort_values('diferencia', ascending=False)


def decidir(notas_base, notas_nuevo, x_tipo, tipo_objetivo=TIPO_OBJETIVO):
    """¿Se queda el peldaño nuevo? Devuelve (tabla por tipo, tabla por paciente del tipo objetivo, veredicto dict)."""
    juntas = juntar_notas(notas_base, notas_nuevo, 'base', 'nuevo')
    tipos = {}
    for tipo, ictal in juntas[juntas.clase == 'ictal'].groupby('tipo'):
        r = comparar_pareado(_del_tipo(juntas, tipo), 'base', 'nuevo')
        n_pac = ictal.patient.nunique()
        x = float(x_tipo.X.get(tipo, X_MINIMO))
        cuenta = n_pac >= MINIMO_PACIENTES_REGLA
        tipos[tipo] = {'pacientes': n_pac, 'AUC base': r['AUC base'], 'AUC nuevo': r['AUC nuevo'],
                       'diferencia': r['diferencia'], 'dif inf': r['dif inf'], 'dif sup': r['dif sup'], 'X': x,
                       'empeora': bool(cuenta and r['dif inf'] < -x),
                       'regla': 'cuenta' if cuenta else 'solo se describe'}
    tabla_tipos = pd.DataFrame(tipos).T.sort_values('pacientes', ascending=False)
    pacientes = por_paciente_objetivo(notas_base, notas_nuevo, tipo_objetivo)
    n = len(pacientes)
    minimo = math.ceil(PACIENTES_MEJORAN[0] / PACIENTES_MEJORAN[1] * n) if n else 0
    mejoran = int(pacientes.mejora.sum()) if n else 0
    objetivo = tabla_tipos.loc[tipo_objetivo] if tipo_objetivo in tabla_tipos.index else None
    mejora_ic = bool(objetivo is not None and objetivo['dif inf'] > 0)
    mejora_pacientes = bool(n and mejoran >= minimo)
    empeoran = [t for t, f in tabla_tipos.iterrows() if f.empeora]
    veredicto = {'mejora_intervalo': mejora_ic, 'pacientes_mejoran': mejoran, 'pacientes': n, 'minimo_pacientes': minimo,
                 'mejora_pacientes': mejora_pacientes, 'tipos_que_empeoran': empeoran,
                 'se_queda': bool((mejora_ic or mejora_pacientes) and not empeoran)}
    return tabla_tipos, pacientes, veredicto
