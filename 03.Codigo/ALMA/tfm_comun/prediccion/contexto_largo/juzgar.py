"""
¿La mejora es de fiar? El resultado con y sin crisis anterior cercana, y la decisión final.

Motivo para cambiar: que cambie cuándo se acepta una versión.
"""

import numpy as np
import pandas as pd

from tfm_comun.deteccion.metricas import auc
from tfm_comun.prediccion.contexto_largo import parametros as P


def auc_por_ronda(notas, clase_positiva='preictal'):
    """La AUC de cada ronda (una crisis y su bloque de calma): Serie con índice (patient, ronda)."""
    return pd.Series({k: auc(g.nota, (g.clase == clase_positiva).to_numpy()) for k, g in notas.groupby(['patient', 'ronda'])})


def rondas_con_crisis_cerca(filas_examen, cerca_h=P.CRISIS_CERCA_H):
    """Qué rondas tienen otra crisis poco antes: Serie de bool con índice (patient, ronda).

    filas_examen: las filas del examen con 'horas_desde_crisis' de cada clip.
    """
    pre = filas_examen[filas_examen.clase == 'preictal']
    return pre.groupby(['patient', 'ronda']).horas_desde_crisis.min() < cerca_h


def con_y_sin_crisis_cerca(notas_de, cerca):
    """Una fila por modelo: la AUC mediana por ronda con todas, solo las que tienen otra cerca y solo las que no."""
    filas = {}
    for nombre, notas in notas_de.items():
        a = auc_por_ronda(notas)
        c = cerca.reindex(a.index)
        filas[nombre] = {'todas': a.median(), 'con otra crisis cerca': a[c].median(), 'sin otra crisis cerca': a[~c].median()}
    return pd.DataFrame(filas).T


def cambio_sin_crisis_cerca(notas, notas_base, cerca):
    """Cambio mediano de AUC frente a la base, solo en las rondas sin otra crisis cerca."""
    d = auc_por_ronda(notas) - auc_por_ronda(notas_base)
    return float(d[~cerca.reindex(d.index)].median())


def decidir(comparacion, tablas, notas, cerca, auc_tonto):
    """Añade a la comparación las dos condiciones para fiarse y el veredicto de cada versión.

    ✅ se acepta: pasa el listón y las dos condiciones · ⚠️ gana, pero no es de fiar · ❌ no gana.
    """
    t = comparacion.copy()
    t['cambio sin crisis cerca'] = [cambio_sin_crisis_cerca(notas[v], notas[P.BASE], cerca) for v in t.index]
    t['aguanta sin crisis cerca'] = t['cambio sin crisis cerca'] >= 0
    t['gana al modelo tonto'] = [float(tablas[v].auc.median()) > auc_tonto for v in t.index]
    fiable = t['aguanta sin crisis cerca'].astype(bool) & t['gana al modelo tonto'].astype(bool)
    gana = t.gana.astype(bool)
    t['veredicto'] = np.select([gana & fiable, gana], ['✅ se acepta', '⚠️ gana, pero no es de fiar'], '❌ no gana')
    return t


def elegida(decision, columna='cambio mediano de AUC'):
    """La versión aceptada con más mejora (None si ninguna)."""
    ok = decision[decision.veredicto.str.startswith('✅')]
    return None if ok.empty else ok[columna].astype(float).idxmax()
