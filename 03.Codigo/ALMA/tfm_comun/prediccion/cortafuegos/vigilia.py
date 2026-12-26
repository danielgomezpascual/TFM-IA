"""
Cuánto de despierto está el niño en cada minuto, y la mezcla con la nota de la GRU.

Motivo para cambiar: que cambie cómo se mide la vigilia o cómo se mezcla.

Dormido, el EEG es lento (mucha delta, poca beta); despierto, al revés. La resta de las dos da un número por minuto. Es una medida INDIRECTA:
nadie ha anotado el sueño en 🧒 CHB-MIT. No aprende nada de las crisis: la dirección (despierto = más riesgo) es la misma para todos los niños.
"""

import warnings

import numpy as np
import pandas as pd

from tfm_comun.linea_base.medidas_clip import columnas_banda
from tfm_comun.prediccion.alarmas import suavizar_causal
from tfm_comun.prediccion.cortafuegos import parametros as P


def lentitud_de_un_nino(ruta_npy, id_clips, lote=500):
    """Un número por minuto: delta menos beta, de media en los 16 canales. id_clips: en el orden del .npy de F03.21.CHB."""
    guardado = np.load(ruta_npy, mmap_mode='r')                       # (minutos, 60 s, 16 canales, 40 Hz), en log10
    assert len(guardado) == len(id_clips), f'{ruta_npy.name}: {len(guardado)} minutos guardados y {len(id_clips)} esperados'
    columnas, partes = columnas_banda(), []
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)               # un canal vacío da NaN, sin avisar
        for i in range(0, len(guardado), lote):
            x = np.asarray(guardado[i:i + lote], np.float32)
            nivel = {b: np.nanmean(np.nanmean(x[..., columnas[b]], axis=-1), axis=1) for b in (P.LENTAS, P.RAPIDAS)}   # (minutos, canales)
            partes.append(np.nanmean(nivel[P.LENTAS], axis=1) - np.nanmean(nivel[P.RAPIDAS], axis=1))
    return pd.Series(np.concatenate(partes), index=np.asarray(id_clips), name='lentitud')


def vigilia(notas, reparto, lentitud):
    """De 0 (de lo más lento de su calma) a 1 (de lo más despierto). Se compara con la calma de ESTUDIO de esa crisis, nunca con la del examen."""
    calma = reparto[reparto.entrenar & (reparto.clase != 'preictal')].groupby(['patient', 'ronda']).id_clip
    nota = pd.Series(np.nan, index=notas.index)
    for clave, g in notas.groupby(['patient', 'ronda']):
        suya = np.sort(lentitud.loc[calma.get_group(clave)].dropna().to_numpy(float))
        nota[g.index] = 1 - np.searchsorted(suya, lentitud.loc[g.id_clip].to_numpy(float)) / len(suya)
    return notas.assign(nota=nota)


def media_reciente(notas, segundos=P.SUAVIZADO_S):
    """Cada nota, cambiada por la media de las de los últimos `segundos` (solo pasado, dentro de cada crisis)."""
    n = notas.assign(fin_s=notas.t_s + notas.segundos).sort_values(['patient', 'ronda', 'fin_s'])
    partes = [pd.Series(suavizar_causal(g.fin_s, g.nota, segundos), index=g.index) for _, g in n.groupby(['patient', 'ronda'])]
    return notas.assign(nota=pd.concat(partes).reindex(notas.index))


def modelos(gru, reparto, lentitud):
    """{modelo: notas} a partir de las notas de la GRU: ella sola, suavizada, solo la vigilia y la candidata."""
    v = vigilia(gru, reparto, lentitud)
    return {'G': gru, 'G20': media_reciente(gru), 'V': v, 'C': media_reciente(gru.assign(nota=(gru.nota + v.nota) / 2))}
