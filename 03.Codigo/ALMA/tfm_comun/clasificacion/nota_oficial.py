"""La nota de la clasificación: F1 macro y AUC macro con los tres tipos (F05.33.TUSZ).

Motivo para cambiar: que cambie con qué cifras se resume el clasificador.

    F1 macro    la principal, fijada antes de abrir 🟢 eval (F05.09). ¿Acierta el tipo? Media de la F1 de los tres.
    AUC macro   la complementaria, añadida el 2026-12-23, después de abrirlo. ¿Separa cada tipo de los demás? Media de las tres.
                Cada crisis cuenta lo mismo. A cara o cruz sale 0,5.
"""

import numpy as np
import pandas as pd

from tfm_comun.clasificacion.metricas import auc_clase, por_clase
from tfm_comun.clasificacion.parametros import CLASES_3

VECES, NIVEL, SEMILLA = 2000, 0.95, 42


def nota(notas):
    return {'F1 macro': float(por_clase(notas).F1.mean()), 'AUC macro': float(np.mean([auc_clase(notas, c) for c in CLASES_3]))}


def por_tipo(notas):
    t = por_clase(notas)
    acertadas = notas.groupby('clase_tang').acierto.sum().reindex(t.index)
    return pd.DataFrame({'crisis': t.crisis, 'pacientes': t.pacientes, 'acertadas': acertadas, '% acertadas': 100 * acertadas / t.crisis, 'F1': t.F1, 'AUC': [auc_clase(notas, c) for c in t.index]})


def con_intervalo(notas):
    """(tabla con valor, desde y hasta, sorteos que no valen). Se sortean pacientes; si en un sorteo falta algún tipo no hay AUC
    posible, y ese sorteo se aparta en las DOS cifras. Si son muchos, el intervalo sale más estrecho de lo real: hay que decirlo."""
    notas = notas.reset_index(drop=True)
    filas, rng = list(notas.groupby('patient').indices.values()), np.random.default_rng(SEMILLA)
    valores, sin_tipo = [], 0
    for _ in range(VECES):
        n = notas.iloc[np.concatenate([filas[i] for i in rng.integers(0, len(filas), len(filas))])]
        if n.clase_tang.nunique() < len(CLASES_3):
            sin_tipo += 1
            continue
        valores.append(nota(n))
    v, cola = pd.DataFrame(valores), (1 - NIVEL) / 2
    return pd.DataFrame({'valor': nota(notas), 'desde': v.quantile(cola), 'hasta': v.quantile(1 - cola)}), sin_tipo
