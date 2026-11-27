"""Cómo se guardan y se leen los clips del adaptador: un .npy por tramo con todos sus clips.

Motivo para cambiar: que cambie el formato o la organización de los clips en disco.

    ruta_clips(corpus)/<misma ruta que su .npy de F02.02>      array (clips, pasos, 16, 40), float16

Un .npy por TRAMO (no uno por clip): miles de ficheros diminutos serían lentos de leer. Cada fila de
clips_<corpus>.csv dice en qué .npy está su clip ('ruta_clips') y en qué fila ('fila').
float16: la log-FFT (log10 de µV) va más o menos de -2 a +5; float16 la guarda con 3 cifras, de sobra. NaN = relleno.
"""

import os

import numpy as np

TIPO_DATO = np.float16


def guardar_clips(ruta, lfft):
    """Guarda los clips de un tramo de forma segura (primero a .tmp y luego se renombra: nunca queda a medias)."""
    ruta.parent.mkdir(parents=True, exist_ok=True)
    temporal = ruta.with_name(ruta.name + '.tmp')
    with open(temporal, 'wb') as f:
        np.save(f, np.asarray(lfft, dtype=TIPO_DATO))
    os.replace(temporal, ruta)


def cargar_clips(ruta, filas=None):
    """Lee los clips de un tramo (mapeado en memoria: solo se lee lo que se usa). filas: lista de filas, o None = todas."""
    clips = np.load(ruta, mmap_mode='r')
    return clips if filas is None else np.asarray(clips[filas])


def bytes_clips(n_clips, pasos, canales=16, frecuencias=40):
    """Lo que ocuparán n_clips en disco: clips × pasos × canales × frecuencias × 2 bytes (float16)."""
    return n_clips * pasos * canales * frecuencias * np.dtype(TIPO_DATO).itemsize
