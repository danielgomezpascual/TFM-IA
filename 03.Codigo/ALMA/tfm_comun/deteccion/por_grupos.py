"""
Las cifras de detección por grupos: por tipo de crisis, por paciente y en los controles de F02.04.TUSZ.

Motivo para cambiar: que cambie cómo se reparten las cifras por grupos.

    Por tipo:     cada tipo de crisis (⚡ de ese tipo) frente a TODO el 💤 del examen. ¿Se detectan igual de bien
                  las ausencias (🟩 absz) que las focales (🟥 fnsz)?
    Por paciente: la AUC dentro de cada paciente (sus ⚡ frente a sus 💤). Dice si el modelo funciona en la mayoría
                  de pacientes o solo en unos pocos con muchas crisis.
    Controles:    el mismo modelo en los dos exámenes "sin pistas" de F02.04.TUSZ. Si la AUC cae mucho, el modelo
                  estaba usando un atajo (dónde está el clip en el fichero, o si el fichero tiene crisis).
"""

import numpy as np
import pandas as pd

from tfm_comun.deteccion.metricas import auc, cifras
from tfm_comun.deteccion.parametros import MINIMO_CRISIS_TIPO, MINIMO_PACIENTES_TIPO, UMBRAL_DETECCION


def por_tipo(notas, umbral=UMBRAL_DETECCION):
    """Una fila por tipo de crisis: crisis, pacientes, AUC (frente a todo el 💤), sensibilidad y crisis detectadas."""
    inter = notas[notas.clase == 'interictal']
    filas = {}
    for tipo, ictal in notas[notas.clase == 'ictal'].groupby('tipo'):
        c = cifras(pd.concat([ictal, inter]), umbral, con_intervalo=False)
        aviso = '' if (c['crisis'] >= MINIMO_CRISIS_TIPO and ictal.patient.nunique() >= MINIMO_PACIENTES_TIPO) \
            else '⚠️ pocas crisis o pacientes'
        filas[tipo] = {'grupo': ictal.grupo.iloc[0], 'crisis': c['crisis'], 'pacientes': ictal.patient.nunique(),
                       'clips ⚡': c['clips ⚡'], 'AUC': c['AUC'], 'sensibilidad (clip)': c['sensibilidad (clip)'],
                       'crisis detectadas': c['crisis detectadas'], 'aviso': aviso}
    tabla = pd.DataFrame(filas).T.sort_values('crisis', ascending=False)
    return tabla.astype({'crisis': int, 'pacientes': int, 'clips ⚡': int, 'AUC': float, 'sensibilidad (clip)': float,
                         'crisis detectadas': float})


def por_grupo_inicio(notas, umbral=UMBRAL_DETECCION):
    """Como por_tipo(), pero por grupo de inicio (focal, generalizada, ausencia)."""
    return por_tipo(notas.assign(tipo=notas.grupo), umbral).drop(columns='grupo')


def por_paciente(notas, clase_positiva='ictal'):
    """Una fila por paciente con las dos clases: crisis, clips de cada clase y su AUC dentro del paciente."""
    filas = {}
    for paciente, n in notas.groupby('patient'):
        y = (n.clase == clase_positiva).to_numpy()
        if y.all() or not y.any():
            continue
        filas[paciente] = {'crisis': n.loc[y, 'crisis_id'].nunique(), 'clips ⚡': int(y.sum()),
                           'clips 💤': int((~y).sum()), 'AUC': auc(n.nota, y)}
    return pd.DataFrame(filas).T.astype({'crisis': int, 'clips ⚡': int, 'clips 💤': int, 'AUC': float})


def en_controles(notas, controles, umbral=UMBRAL_DETECCION):
    """Las cifras del examen normal y de cada control, con las mismas notas (los clips de los controles están en el
    reparto, así que ya tienen nota).

    Parámetros:
        notas: notas de un examen (con 'id_clip'). controles: {nombre: DataFrame del control (con 'id_clip', 'usar')}.
    Devuelve: una fila por examen ('normal' y cada control) con clips, pacientes, AUC y la caída frente al normal.
    """
    filas = {'normal': cifras(notas, umbral, con_intervalo=False)}
    nota_por_clip = notas.set_index('id_clip').nota
    for nombre, control in controles.items():
        c = control[control.usar & control.id_clip.isin(nota_por_clip.index)]
        c = notas.set_index('id_clip').loc[c.id_clip].reset_index()
        filas[nombre] = cifras(c, umbral, con_intervalo=False) if len(c) else {}
    tabla = pd.DataFrame(filas).T
    enteros = ['pacientes', 'crisis', 'clips ⚡', 'clips 💤']
    tabla[enteros] = tabla[enteros].astype('Int64')
    numeros = [c for c in tabla.columns if c not in enteros]
    tabla[numeros] = tabla[numeros].astype(float)
    tabla['caída de AUC'] = tabla.AUC - tabla.loc['normal', 'AUC']
    return tabla
