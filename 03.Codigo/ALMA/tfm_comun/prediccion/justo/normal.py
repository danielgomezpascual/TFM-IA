"""
Lo normal de las últimas horas de un niño, y restarlo.

Motivo para cambiar: que cambie qué horas cuentan como "lo normal" o de qué se resta.

En sencillo: en vez de "tiene 38 de fiebre", "tiene 2 grados más que esta mañana". El EEG cambia solo a lo largo del día (sueño, medicación, electrodos
que se secan). Restando lo normal, el modelo ve lo que se sale de lo habitual.

Solo se usa el pasado, y sin etiquetas. Se calcula con TODOS los minutos grabados (F03.13.CHB), no con los clips guardados: delante de los ⏳ faltan
clips, y esa falta delataba la respuesta (un modelo que solo veía cuánta historia había sacaba una AUC de 0,87).
"""

import numpy as np

from tfm_comun.linea_base.medidas_clip import columnas_banda
from tfm_comun.prediccion.justo import parametros as P

MINUTO_S = 60


def lo_normal(minutos, t_clips):
    """Lo normal de cada clip de un niño.

    minutos: 't_s' (inicio de cada minuto, en orden) y 'nivel' (minutos, 80), de F03.13.CHB. t_clips: inicio de cada clip.
    Devuelve (normal (clips, 80), historia (clips, 3)). historia: minutos usados, a cuántas horas están de media y a cuántas el más reciente.
        Sin historia suficiente: normal = NaN e historia = (0, 0, 0).
    """
    t, x, clips = np.asarray(minutos['t_s'], float), np.asarray(minutos['nivel'], float), np.asarray(t_clips, float)
    suma = np.vstack([np.zeros((1, x.shape[1])), np.cumsum(np.nan_to_num(x), axis=0)])
    cuantos = np.vstack([np.zeros((1, x.shape[1])), np.cumsum(np.isfinite(x), axis=0)])
    suma_t = np.r_[0, np.cumsum(t)]
    acaba = t + MINUTO_S
    antes = np.searchsorted(acaba, clips + 1e-3, side='right')                        # minutos que ya han acabado
    hasta = np.searchsorted(acaba, clips - 60 * P.RECIENTE_MIN + 1e-3, side='right')
    desde = np.searchsorted(t, clips - 3600 * P.NORMAL_H)
    corta = hasta - desde < P.MIN_HISTORIA
    desde, hasta = np.where(corta, 0, desde), np.where(corta, antes, hasta)           # el principio de la grabación: todo lo que haya
    n = hasta - desde
    sin = n < P.MIN_HISTORIA
    with np.errstate(invalid='ignore', divide='ignore'):
        normal = (suma[hasta] - suma[desde]) / (cuantos[hasta] - cuantos[desde])
        media_h = (clips - (suma_t[hasta] - suma_t[desde]) / np.maximum(n, 1)) / 3600
    ultimo_h = (clips - t[np.maximum(hasta - 1, 0)]) / 3600
    normal[sin] = np.nan
    historia = np.stack([n, media_h, ultimo_h], axis=1)
    historia[sin] = 0
    return normal.astype(np.float32), historia.astype(np.float32)


def restar_a_medidas(medidas, normal):
    """Las 160 medidas con el nivel (las 80 primeras) menos lo normal. La variación no cambia: ya compara cada segundo con su minuto."""
    salida = medidas.copy()
    salida[:, :normal.shape[1]] -= np.nan_to_num(normal)
    return salida


def restar_a_clips(lfft, normal, n_canales=16):
    """Los clips (n, segundos, 16, 40) menos lo normal: a cada frecuencia, lo normal de su banda en su canal."""
    bandas = columnas_banda()
    por_banda = np.nan_to_num(normal).reshape(len(normal), len(bandas), n_canales)
    resta = np.zeros((len(lfft), n_canales, lfft.shape[-1]), dtype=np.float32)
    for i, columnas in enumerate(bandas.values()):
        resta[:, :, columnas] = por_banda[:, i, :, None]
    return (lfft - resta[:, None]).astype(np.float16)
