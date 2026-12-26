"""
El estudio como el de Truong: en cada ronda, TODA la calma de las otras rondas, sin emparejarla por hora.

Motivo para cambiar: que cambie qué calma se estudia.

El nuestro (F02.06) coge poca calma, a las mismas horas que los ⏳, para que el modelo no aprenda la hora. Truong usa toda la que hay.
Más ejemplos, pero también más riesgo de aprender la hora: por eso se prueban las dos.
"""

import numpy as np
import pandas as pd

from tfm_comun.prediccion.truong import parametros as P


def reparto_truong(reparto, separacion_min=P.SEPARACION_MIN):
    """El reparto con el mismo examen y los mismos ⏳ de estudio, y la calma de estudio cambiada.

    reparto: un esquema, con 't_s'. La calma de cada ronda es la del examen de las demás rondas del niño, menos la que queda a menos
    de separacion_min de la del examen. Los pesos igualan las dos clases.
    """
    examina = reparto[(reparto.papel == 'examen') & reparto.usar]
    calma = examina[examina.clase == 'interictal']
    nuevas = []
    for (nino, ronda), pre in reparto[reparto.entrenar & (reparto.peso_entreno > 0) & (reparto.clase == 'preictal')].groupby(['patient', 'ronda']):
        del_nino = calma[calma.patient == nino]
        otras, suya = del_nino[del_nino.ronda != ronda], np.sort(del_nino.t_s[del_nino.ronda == ronda].to_numpy(float))
        otras = otras[~otras.id_clip.isin(del_nino.id_clip[del_nino.ronda == ronda])].drop_duplicates('id_clip')
        if len(suya):
            t = otras.t_s.to_numpy(float)
            k = np.searchsorted(suya, t)
            lejos = np.minimum(np.abs(t - suya[np.clip(k, 0, len(suya) - 1)]), np.abs(t - suya[np.clip(k - 1, 0, len(suya) - 1)]))
            otras = otras[lejos >= 60 * separacion_min + P.CLIP_S]
        nuevas.append(otras.assign(ronda=ronda, papel='estudio', usar=False, entrenar=True, segundos_entreno=otras.segundos_validos,
                                   peso_entreno=pre.peso_entreno.sum() / max(len(otras), 1)))
    quitar = reparto.papel.ne('examen') & reparto.clase.eq('interictal')
    return pd.concat([reparto[~quitar], *nuevas], ignore_index=True)
