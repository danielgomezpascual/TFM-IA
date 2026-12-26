"""SHAP por ritmos: cuánto pone cada ritmo (delta, theta, alfa, beta y gamma) en la nota de CUALQUIER modelo que lea la log-FFT (Fase 6).

Motivo para cambiar: que cambie cómo se reparte la nota entre los ritmos.

XGBoost sabe repartir su nota él solo (shap_xgboost.py). Una red no, así que aquí se hace a mano, con la definición de Shapley:
como en un equipo de 5 personas, se mira cuánto mejora el resultado al entrar cada una, en todos los órdenes posibles.
Con 5 ritmos hay solo 32 equipos: se prueban todos y la cuenta es exacta. "No estar" = ese ritmo se cambia por el de un rato de calma.

    por_ritmo(puntuar, lfft, rellenos)  ->  (Series con los puntos de cada ritmo, nota con todo en calma)
    La suma de los puntos es justo la nota del clip menos la nota de la calma.
"""

from itertools import product
from math import factorial

import numpy as np
import pandas as pd

from tfm_comun.linea_base.medidas_clip import columnas_banda


def por_ritmo(puntuar, lfft, rellenos):
    """puntuar: función clips (n, pasos, canales, frecuencias) -> notas (n,), en puntos. lfft: un clip. rellenos: clips de calma del mismo tamaño."""
    bandas = columnas_banda()
    n, equipos = len(bandas), np.array(list(product((False, True), repeat=len(bandas))))
    columna_de = np.zeros(lfft.shape[-1], int) - 1
    for i, c in enumerate(bandas.values()):
        columna_de[c] = i
    esta = np.concatenate([equipos, np.ones((len(equipos), 1), bool)], axis=1)[:, columna_de]      # las frecuencias sin banda no se tocan
    notas = np.mean([puntuar(np.where(esta[:, None, None, :], lfft[None], r[None]).astype(np.float32)) for r in rellenos], axis=0)
    nota_de = {tuple(e): float(v) for e, v in zip(equipos, notas)}
    puntos = {}
    for i, banda in enumerate(bandas):
        total = 0.0
        for e in equipos[~equipos[:, i]]:
            con = e.copy()
            con[i] = True
            k = int(e.sum())
            total += factorial(k) * factorial(n - k - 1) / factorial(n) * (nota_de[tuple(con)] - nota_de[tuple(e)])
        puntos[banda] = total
    return pd.Series(puntos, name='puntos'), nota_de[(False,) * n]
