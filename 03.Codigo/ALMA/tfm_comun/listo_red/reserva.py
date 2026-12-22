"""Completar el 💤 de entrenamiento de un paciente con su 💤 de reserva.

Motivo para cambiar: que cambie cómo se eligen los clips de reserva.

En sencillo: F02.03 eligió, en cada paciente, tantos minutos de 💤 como de crisis. Al cortar en clips de 12 s
(F02.05) y quitar los planos, algunos pacientes se quedan con MENOS clips de 💤 que de crisis. Si a ese paciente
le sobra 💤 sin usar (el que solo servía para examinar), se cogen de ahí los clips que faltan.

Se eligen repartidos a lo largo de su grabación (uno cada tantos), no al azar ni todos seguidos: así se parecen
más al resto de su 💤 (distintos momentos del día y de la sesión).
"""

import numpy as np
import pandas as pd

ORIGEN_F0203 = 'F02.03 (equilibrado)'
ORIGEN_RESERVA = 'reserva (F02.06)'


SIN_ORIGEN = '—'          # el clip no entrena


def faltan_por_paciente(entreno, clase_positiva, columna_cantidad=None):
    """Cuántos clips de 💤 le faltan a cada paciente para tener tantos como de la clase positiva.

    Parámetros:
        entreno: filas que se usan para entrenar (de una partición), con 'patient' y 'clase'.
        columna_cantidad: None = cada clip cuenta 1. Con clips solapados (⚡ de 🏥 TUSZ) se cuenta 'peso_base' (lo
            que vale cada clip en clips sin solape, pesos.peso_por_segundos_crisis): si no, la reserva buscaría 💤 de más.
    Devuelve:
        Serie paciente -> clips de 💤 que faltan (0 si no falta ninguno).
    """
    if columna_cantidad is None:
        cuenta = entreno.groupby(['patient', 'clase']).size().unstack(fill_value=0)
    else:
        cuenta = entreno.groupby(['patient', 'clase'])[columna_cantidad].sum().unstack(fill_value=0)
    for c in [clase_positiva, 'interictal']:
        if c not in cuenta:
            cuenta[c] = 0
    return np.floor(cuenta[clase_positiva] - cuenta['interictal'] + 1e-9).clip(lower=0).astype(int)


def elegir_repartidos(candidatos, n):
    """n filas de candidatos repartidas a lo largo de la grabación (ordenadas por fichero y segundo)."""
    if n <= 0 or candidatos.empty:
        return candidatos.iloc[0:0]
    ordenados = candidatos.sort_values(['file', 'inicio_s', 'clip_desde_s'])
    posiciones = np.unique(np.linspace(0, len(ordenados) - 1, min(n, len(ordenados))).round().astype(int))
    return ordenados.iloc[posiciones]


def completar_con_reserva(reparto, clase_positiva, columna_entreno='equilibrado', splits=('train', 'dev'), excluir=None,
                          columna_cantidad=None):
    """Marca qué filas se usan para entrenar (columna 'entrenar'), completando el 💤 con la reserva del paciente.

    Parámetros:
        reparto: reparto con 'usar' (de marcar_planos), 'split', 'patient', 'clase' y la columna de entreno de F02.03.
        clase_positiva: 'ictal' (🏥 TUSZ) o 'preictal' (🧒 CHB-MIT).
        columna_entreno: la columna de F02.03 que dice qué se entrena ('equilibrado' en 🏥 TUSZ).
        splits: particiones en las que se entrena (🟢 eval nunca).
        excluir: máscara de filas que no entrenan nunca, ni como reserva (🏥 TUSZ: el 💤 con descargas dudosas).
        columna_cantidad: cómo se cuenta lo que falta (faltan_por_paciente).
    Devuelve:
        (reparto con 'entrenar' y 'origen_entreno', tabla por paciente: faltaban, había en reserva, se añaden).
    """
    reparto = reparto.copy()
    apto = reparto['usar'] if excluir is None else reparto['usar'] & ~excluir
    base = reparto[columna_entreno].astype(bool) & apto & reparto['split'].isin(splits)
    reparto['entrenar'] = base
    reparto['origen_entreno'] = np.where(base, ORIGEN_F0203, SIN_ORIGEN)
    filas = []
    for split in splits:
        entreno = reparto[base & (reparto.split == split)]
        reserva = reparto[~base & apto & (reparto.split == split) & (reparto.clase == 'interictal')]
        por_paciente = reserva.groupby('patient')
        for paciente, faltan in faltan_por_paciente(entreno, clase_positiva, columna_cantidad).items():
            if faltan == 0:
                continue
            candidatos = por_paciente.get_group(paciente) if paciente in por_paciente.groups else reserva.iloc[0:0]
            elegidos = elegir_repartidos(candidatos, int(faltan))
            reparto.loc[elegidos.index, 'entrenar'] = True
            reparto.loc[elegidos.index, 'origen_entreno'] = ORIGEN_RESERVA
            filas.append({'split': split, 'patient': paciente, 'faltaban': int(faltan),
                          'en reserva': len(candidatos), 'se añaden': len(elegidos)})
    tabla = pd.DataFrame(filas, columns=['split', 'patient', 'faltaban', 'en reserva', 'se añaden'])
    return reparto, tabla
