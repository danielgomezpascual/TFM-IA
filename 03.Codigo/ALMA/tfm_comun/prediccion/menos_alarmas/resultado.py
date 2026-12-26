"""
Las cifras cuando en algunas crisis la alarma está apagada, y si eso es mejorar.

Motivo para cambiar: que cambie cómo se cuentan las crisis en las que el sistema se calla.

Una crisis con la alarma apagada cuenta como NO avisada, y sus horas de calma cuentan como horas sin falsas alarmas: es lo que viviría la familia.
La prueba del azar usa solo las encendidas: una alarma apagada tampoco acierta por casualidad.
"""

import pandas as pd

from tfm_comun.prediccion.cierre.limpias import solo_rondas
from tfm_comun.prediccion.cierre_justo.listones import cifras, por_nino
from tfm_comun.prediccion.menos_alarmas import parametros as P


def con_silencio(notas, umbral, encendidas=None):
    """Las cifras de un modelo con un listón. encendidas: índice (patient, ronda) donde suena; None = en todas."""
    todas = notas[['patient', 'ronda']].drop_duplicates()
    horas = notas.segundos[notas.clase != 'preictal'].sum() / 3600
    suena = notas if encendidas is None else solo_rondas(notas, encendidas)
    base = {'crisis': len(todas), 'encendida en': len(suena[['patient', 'ronda']].drop_duplicates())}
    if not len(suena):
        return {**base, 'avisadas': 0, 'avisaría el azar': 0.0, 'p conjunta': 1.0, 'FA/h': 0.0, 'FA al día': 0.0, 'tiempo en aviso': 0.0, 'FA/h, si está encendida': float('nan')}
    c = cifras(por_nino(suena, umbral))
    parte = suena.segundos[suena.clase != 'preictal'].sum() / 3600 / horas           # qué parte de las horas está encendida
    return {**base, 'avisadas': c['avisadas'], 'avisaría el azar': c['avisaría el azar'], 'p conjunta': c['p conjunta'], 'FA/h': c['FA/h'] * parte,
            'FA al día': c['FA al día'] * parte, 'tiempo en aviso': c['tiempo en aviso'] * parte, 'FA/h, si está encendida': c['FA/h']}


def las_cuatro_formas(notas, modelo, encendidas):
    """Una fila por forma de alarma: como hoy, con el listón más alto, callándose y con las dos."""
    alto = P.LISTON[modelo]
    return pd.DataFrame({'hoy': con_silencio(notas, P.LISTON_HOY), 'listón': con_silencio(notas, alto),
                         'callarse': con_silencio(notas, P.LISTON_HOY, encendidas), 'las dos': con_silencio(notas, alto, encendidas)}).T


def veredicto(tabla):
    """Cada forma frente a 'hoy'. ✅ mejora: quita FA, casi no pierde crisis y gana al azar. 🟡 molesta menos, pero avisa menos. ❌ no."""
    hoy, salida = tabla.loc['hoy'], {}
    for forma, r in tabla.drop('hoy').iterrows():
        quita = 1 - r['FA/h'] / hoy['FA/h'] if hoy['FA/h'] else 0.0
        pierde = (hoy.avisadas - r.avisadas) / hoy.crisis
        gana = r['p conjunta'] < P.ALFA
        salida[forma] = {'falsas alarmas que quita': quita, 'crisis que pierde': pierde, 'p conjunta': r['p conjunta'],
                         'veredicto': '❌ no mejora' if quita < P.BAJADA_FA or not gana else '✅ mejora' if pierde <= P.PERDIDA_CRISIS + 1e-9 else '🟡 molesta menos, pero avisa menos'}
    return pd.DataFrame(salida).T
