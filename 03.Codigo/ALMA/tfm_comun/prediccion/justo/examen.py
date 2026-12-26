"""
El examen justo: cada crisis limpia se compara con la calma de SUS horas de alrededor.

Motivo para cambiar: que cambie qué calma se examina con cada crisis o cuál se puede estudiar.

En el examen de antes, la calma era un bloque seguido con más calma de estudio al lado, y el ⏳ estaba en otra zona. Bastaba con saber en qué
momento de la grabación se estaba para acertar. Aquí el ⏳ y su calma son de las mismas horas, y esa zona entera queda fuera del estudio.
"""

import numpy as np
import pandas as pd

from tfm_comun.prediccion.justo import parametros as P


def _horas_a(t, ini, fin):
    return np.maximum(np.maximum(ini - t, t - fin), 0) / 3600


def _distancia_s(t, otros):
    otros = np.sort(otros)
    k = np.searchsorted(otros, t)
    return np.minimum(np.abs(t - otros[np.clip(k, 0, len(otros) - 1)]), np.abs(t - otros[np.clip(k - 1, 0, len(otros) - 1)]))


def reparto_vecino(examen, limpias):
    """El reparto del examen justo, con las columnas de siempre, y una tabla con cada ronda.

    examen: las filas del examen de F02.06.CHB (todas las rondas), con 't_s'. limpias: Serie de bool con índice (patient, ronda).
    Estudio: los ⏳ de todas las demás crisis y la calma que no está en la vecindad ni a menos de SEPARACION_H de la del examen.
    Devuelve (reparto, rondas). Las rondas que no llegan a MIN_CALMA no entran.
    """
    pre = examen[examen.clase == 'preictal'].drop_duplicates('id_clip')
    calma = examen[examen.clase == 'interictal'].drop_duplicates('id_clip')
    partes, rondas = [], []
    for nino, ronda in limpias.index[limpias.to_numpy(bool)]:
        suyo, c = pre[(pre.patient == nino) & (pre.ronda == ronda)], calma[calma.patient == nino]
        ini, fin = suyo.t_s.min(), suyo.t_s.max()
        t = c.t_s.to_numpy(float)
        cerca = _horas_a(t, ini, fin) <= P.VECINDAD_H
        fila = {'patient': nino, 'ronda': ronda, 'calma_examen': int(cerca.sum()), 'antes': int((t[cerca] < ini).sum()), 'despues': int((t[cerca] > fin).sum())}
        estudia = ~cerca & (_distancia_s(t, t[cerca]) > 3600 * P.SEPARACION_H) if cerca.any() else ~cerca
        fila |= {'calma_estudio': int(estudia.sum()), 'entra': bool(cerca.sum() >= P.MIN_CALMA and estudia.sum() >= P.MIN_CALMA)}
        rondas.append(fila)
        if not fila['entra']:
            continue
        otros = pre[(pre.patient == nino) & (pre.ronda != ronda)]
        partes.append(pd.concat([suyo, c[cerca]]).assign(ronda=ronda, papel='examen', usar=True, entrenar=False, peso_entreno=0.0))
        n = (len(otros) + estudia.sum()) / 2
        for clips in (otros, c[estudia]):                     # las dos clases pesan lo mismo
            partes.append(clips.assign(ronda=ronda, papel='estudio', usar=False, entrenar=True, segundos_entreno=clips.segundos_validos,
                                       peso_entreno=n / max(len(clips), 1)))
    return pd.concat(partes, ignore_index=True).assign(esquema=P.ESQUEMA), pd.DataFrame(rondas).set_index(['patient', 'ronda'])
