"""
Con qué detector de ausencias se queda la rama: XGBoost (F03.15.TUSZ), la red o su mezcla (F03.17.TUSZ).

Motivo para cambiar: que cambie la regla para elegir el detector de ausencias.

La regla (parametros.CANDIDATOS, fijada antes de mirar): el detector de ausencias irá AL LADO del general, así que
gana el que, junto al general, avisa más ausencias con ≤ 12 falsas alarmas al día (cifra por pliegues). Empate ->
menos falsas alarmas -> el más sencillo (el orden de CANDIDATOS).
"""

import pandas as pd


def elegir(cifras, candidatos):
    """cifras: {candidato: totales() de la UNIÓN con el general}. Devuelve (elegido, tabla ordenada)."""
    t = pd.DataFrame(cifras).T.loc[list(candidatos)]
    t['_orden'] = range(len(t))
    t = t.sort_values(['avisadas', 'falsas_24h', '_orden'], ascending=[False, True, True])
    return t.index[0], t.drop(columns='_orden')
