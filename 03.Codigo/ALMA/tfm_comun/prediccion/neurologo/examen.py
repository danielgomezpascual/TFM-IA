"""
El examen de F03.02.CHB cuando las medidas cambian de una ronda a otra (la zona de inicio se aprende en cada ronda).

Motivo para cambiar: que cambie cómo se examina un modelo con medidas propias de cada ronda.
"""

import pandas as pd

from tfm_comun.linea_base.por_ronda import puntuar_rondas
from tfm_comun.prediccion.alarmas import resumen_ninos, resumen_rondas
from tfm_comun.prediccion.azar_prediccion import (auc_ninos, comparar_con_azar, prob_aviso_ventanas, techo_auc_azar,
                                                  veredicto_final)


def examinar_por_ronda(reparto, medidas_de, esquema, progreso=None):
    """Como pruebas_entrada/prediccion.examinar(), pero pidiendo las medidas en cada ronda.

    medidas_de: función (niño, ronda) -> (array (clips del niño, medidas), Serie {id_clip: fila}).
    Devuelve (tabla por niño, notas del examen).
    """
    notas = []
    grupos = list(reparto.groupby(['patient', 'ronda']))
    for (nino, ronda), filas in (grupos if progreso is None else progreso(grupos, desc='rondas', leave=False)):
        medidas, posicion = medidas_de(nino, ronda)
        n, _ = puntuar_rondas(filas, medidas, posicion, esquema)
        if len(n):
            notas.append(n)
    notas = pd.concat(notas, ignore_index=True)
    por_ronda, _ = resumen_rondas(notas)
    t = comparar_con_azar(resumen_ninos(por_ronda), prob_aviso_ventanas(notas)[0]).join(auc_ninos(notas))
    t['techo_azar'] = techo_auc_azar(notas)[0]
    t['veredicto'] = veredicto_final(t)
    return t.droplevel('esquema'), notas
