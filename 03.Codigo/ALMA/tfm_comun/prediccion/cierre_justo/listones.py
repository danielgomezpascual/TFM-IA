"""
¿De cuántas crisis se avisa según las falsas alarmas que se acepten?

Motivo para cambiar: que cambie cómo se elige el listón de la alarma.

Comparar dos modelos con el mismo listón engaña: el que suena más, avisa más. Aquí se comparan con las MISMAS falsas alarmas.
El listón de cada niño se elige con los DEMÁS niños: elegirlo mirando el suyo sería copiar en el examen.
"""

import pandas as pd

from tfm_comun.linea_base.por_ronda import COLUMNAS_NOTA, tiempo_clip
from tfm_comun.prediccion.alarmas import resumen_ninos, resumen_rondas
from tfm_comun.prediccion.azar_prediccion import comparar_con_azar, prob_aviso_ventanas
from tfm_comun.prediccion.cierre.conjunta import prueba_conjunta
from tfm_comun.prediccion.cierre_justo import parametros as P
from tfm_comun.prediccion.umbrales_chbmit import UMBRAL_ALARMA

CLAVE = ['patient', 'ronda', 'id_clip']


def notas_completas(guardadas, examen):
    """Las notas guardadas en un CSV (patient, ronda, id_clip, nota), con lo que necesitan las alarmas. examen: las filas del examen del reparto."""
    x = examen.assign(t_s=tiempo_clip(examen), t_fin_tramo_s=examen.t_fin_s, segundos=examen.segundos_validos)
    return x.merge(guardadas[[*CLAVE, 'nota']], on=CLAVE, how='inner', validate='one_to_one')[COLUMNAS_NOTA]


def por_nino(notas, umbral=UMBRAL_ALARMA):
    """Una fila por niño: crisis, avisadas, falsas alarmas, horas y la probabilidad de avisar por casualidad con ese listón."""
    ronda, _ = resumen_rondas(notas, umbral=umbral)
    return comparar_con_azar(resumen_ninos(ronda), prob_aviso_ventanas(notas, umbral=umbral)[0]).droplevel('esquema')


def cifras(tabla):
    """Las cifras de todos los niños juntos."""
    j = prueba_conjunta(tabla)
    fa = tabla.falsas_alarmas.sum() / tabla.horas_inter.sum()
    return {'crisis': j['crisis'], 'avisadas': j['avisadas'], 'avisaría el azar': j['avisaría el azar'], 'p conjunta': j['p conjunta'],
            'FA/h': fa, 'FA al día': 24 * fa, 'tiempo en aviso': tabla.horas_en_aviso.sum() / tabla.horas_inter.sum()}


def barrido(notas, progreso=None):
    """por_nino() con todos los listones: índice (umbral, patient)."""
    listones = P.LISTONES if progreso is None else progreso(P.LISTONES, desc='listones', leave=False)
    return pd.concat({u: por_nino(notas, u) for u in listones}, names=['umbral'])


def elegir_con_los_demas(tablas, objetivo):
    """El listón de cada niño: el más bajo con el que LOS OTROS niños no pasan de `objetivo` FA/h. Devuelve (tabla por niño, listones)."""
    elegido = {}
    for nino in tablas.index.get_level_values('patient').unique():
        otros = tablas.drop(nino, level='patient').groupby('umbral')[['falsas_alarmas', 'horas_inter']].sum()
        valen = otros.index[otros.falsas_alarmas / otros.horas_inter <= objetivo]
        elegido[nino] = valen.min() if len(valen) else P.LISTONES[-1]
    return tablas.loc[[(u, n) for n, u in elegido.items()]].droplevel('umbral'), pd.Series(elegido, name='umbral')
