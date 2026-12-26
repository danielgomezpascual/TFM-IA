"""
Las 6 medidas del neurólogo para cada clip.

Motivo para cambiar: que cambie qué se le cuenta al modelo sobre las puntas y la zona de inicio.

Dos cuentas no dependen de la zona (cuántas puntas hay y si son más de lo normal) y cuatro sí. Como la zona se aprende con las
crisis de estudio, cambia un poco de una ronda a otra: por eso las medidas se montan ronda a ronda.
Solo cuentan minutos que ya han acabado. Las puntas van por minuto GRABADO: un hueco no baja la cuenta.
"""

import warnings

import numpy as np

from tfm_comun.linea_base.parametros import BANDAS_CLIP_HZ
from tfm_comun.prediccion.neurologo import parametros as P
from tfm_comun.prediccion.neurologo.foco import ESPEJO

_BANDAS = list(BANDAS_CLIP_HZ)


def pasado_de_clips(minutos, t_clips):
    """Lo que hace falta del pasado de cada clip de un niño: puntas por minuto (10 y 60 min) y lentitud (10 min) por canal."""
    inicio, t_clips = minutos['t_s'], np.asarray(t_clips, dtype=float)
    hasta = np.searchsorted(inicio + 60, t_clips + 1e-3, side='right')
    ventana = {v: np.searchsorted(inicio, t_clips - 60 * v - 60 + 1e-3) for v in (P.CORTA_MIN, P.NORMAL_MIN)}  # como historia.py
    puntas = np.concatenate([np.zeros((1, minutos['puntas'].shape[1])), np.cumsum(minutos['puntas'], axis=0, dtype=np.float64)])

    def ritmo(v):
        n = hasta - ventana[v]
        return np.where(n[:, None] > 0, (puntas[hasta] - puntas[np.minimum(ventana[v], hasta)]) / np.maximum(n, 1)[:, None], np.nan)

    nivel = minutos['nivel'].reshape(len(inicio), len(_BANDAS), -1)
    b = {k: nivel[:, i] for i, k in enumerate(_BANDAS)}
    lento = (b['delta'] + b['theta'] - b['alfa'] - b['beta']) / 2
    lento10 = np.full((len(t_clips), lento.shape[1]), np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', category=RuntimeWarning)
        for i, (a, z) in enumerate(zip(ventana[P.CORTA_MIN], hasta)):
            if z > a:
                lento10[i] = np.nanmean(lento[a:z], axis=0)
    return {'puntas10': ritmo(P.CORTA_MIN), 'puntas60': ritmo(P.NORMAL_MIN), 'lento10': lento10}


def seis_medidas(pasado, zona):
    """float32 (clips, 6), en el orden de parametros.MEDIDAS. zona: los 3 canales donde empiezan las crisis del niño."""
    resto = [c for c in range(16) if c not in zona]
    log = lambda x: np.log1p(np.asarray(x, dtype=float))               # de 0 a 1 punta importa más que de 20 a 21
    p10, p60, lento = pasado['puntas10'], pasado['puntas60'], pasado['lento10']
    en_zona, fuera = log(p10[:, zona].mean(axis=1)), log(p10[:, resto].mean(axis=1))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', category=RuntimeWarning)
        lento_zona, lento_espejo = np.nanmean(lento[:, zona], axis=1), np.nanmean(lento[:, [ESPEJO[c] for c in zona]], axis=1)
    return np.stack([log(p10[:, -1]), log(p10[:, -1]) - log(p60[:, -1]), en_zona, en_zona - fuera,
                     lento_zona, lento_zona - lento_espejo], axis=1).astype(np.float32)
