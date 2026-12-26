"""
Lo que mira el supervisor en cada minuto.

Motivo para cambiar: que cambie una medida, qué es "lo normal del niño" o cómo funciona la memoria.

El supervisor aprende de otros niños, y cada niño tiene un EEG más o menos fuerte. Por eso el EEG no se mira en µV, sino frente a lo normal de
ESE niño: su calma de estudio, la misma que ya conoce la GRU en esa crisis. Nunca se usa la calma del examen.
"""

import warnings

import numpy as np
import pandas as pd

from tfm_comun.prediccion.supervisor import parametros as P

CLAVE = ['patient', 'ronda', 'id_clip']


def niveles_de_un_nino(ruta_npy, filas, lote=500):
    """Una fila por minuto del niño: sus 8 medidas de EEG sin comparar todavía. filas: id_clip y pico_uv, en el orden del .npy."""
    guardado = np.load(ruta_npy, mmap_mode='r')                       # (minutos, 60 s, 16 canales, 40 Hz), en log10
    assert len(guardado) == len(filas), f'{ruta_npy.name}: {len(guardado)} minutos guardados y {len(filas)} esperados'
    partes = []
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)               # un minuto entero vacío da NaN, sin avisar
        for i in range(0, len(guardado), lote):
            x = np.asarray(guardado[i:i + lote], np.float32)
            por_canal = np.nanmean(x, axis=1)                         # (minutos, canales, Hz)
            por_segundo = np.nanmean(x, axis=(2, 3))                  # (minutos, segundos)
            canal = np.nanmean(por_canal, axis=2)
            m = {b: np.nanmean(por_canal[..., desde - 1:hasta], axis=(1, 2)) for b, (desde, hasta) in P.BANDAS_HZ.items()}
            m['saltos'] = np.nanmax(por_segundo, axis=1) - np.nanmedian(por_segundo, axis=1)
            m['canal_raro'] = np.nanmax(np.abs(canal - np.nanmedian(canal, axis=1, keepdims=True)), axis=1)
            partes.append(pd.DataFrame(m))
    n = pd.concat(partes, ignore_index=True)
    n['pico'] = np.log10(np.maximum(filas.pico_uv.to_numpy(float), 1))
    return n[list(P.DEL_EEG)].assign(id_clip=filas.id_clip.to_numpy())


def frente_a_lo_normal(examen, estudio, niveles):
    """Las medidas de EEG de cada minuto del examen, comparadas con la calma de estudio de esa misma crisis.

    examen, estudio: filas con patient, ronda, id_clip (estudio: solo calma). niveles: tabla con id_clip como índice.
    0 = lo normal en ese niño; 1 = se aparta lo que suele variar (mediana y desviación robusta, para que un golpe no lo estropee).
    """
    columnas = list(P.DEL_EEG)
    suyo = estudio.groupby(['patient', 'ronda']).id_clip
    partes = []
    for clave, g in examen.groupby(['patient', 'ronda']):
        normal = niveles.loc[suyo.get_group(clave), columnas].to_numpy(float)
        centro = np.nanmedian(normal, axis=0)
        varia = np.maximum(1.4826 * np.nanmedian(np.abs(normal - centro), axis=0), 1e-3)
        z = (niveles.loc[g.id_clip, columnas].to_numpy(float) - centro) / varia
        partes.append(pd.DataFrame(np.clip(z, -P.TOPE_Z, P.TOPE_Z), index=g.index, columns=columnas))
    return pd.concat(partes).reindex(examen.index)


def bloques(notas):
    """El bloque de memoria de cada minuto y cuántos minutos anteriores tiene dentro. Índice, el de notas."""
    n = notas.sort_values(['patient', 'ronda', 'id_tramo', 't_s'])
    trozo = n.clip_desde_s // (60 * P.BLOQUE_MIN)
    mismo = [n.patient, n.ronda, n.id_tramo, trozo]
    corte = n.t_s.groupby(mismo).diff().fillna(np.inf) > P.SALTO_MAXIMO_S
    bloque = corte.cumsum()
    return pd.DataFrame({'bloque': bloque, 'previos': n.groupby(bloque).cumcount()}).reindex(notas.index)


def forma_de_la_nota(notas):
    """Las medidas de la nota de la GRU: la de ahora y cómo venía en los últimos MEMORIA_MIN minutos (solo pasado)."""
    b = bloques(notas)
    n = notas.assign(bloque=b.bloque).sort_values(['bloque', 't_s'])
    ultimos = lambda x: x.groupby(n.bloque).rolling(P.MEMORIA_MIN, min_periods=1).mean().droplevel(0)
    media = ultimos(n.nota)
    return pd.DataFrame({'nota': n.nota, 'nota_media': media, 'nota_subida': n.nota - media,
                         'altos': ultimos((n.nota >= P.LISTON_GRU).astype(float))}).reindex(notas.index)
