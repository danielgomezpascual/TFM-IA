"""Quitar los pitidos de máquinas: un filtro de muesca muy estrecho en cada aguja, solo donde F02.04.CHB lo pidió.

Motivo para cambiar: que cambie cómo se quitan las agujas (anchura, tipo de filtro).

En sencillo: una aguja es un "pitido" de una máquina en una frecuencia exacta (p. ej. 16 Hz). Si en un niño sale
solo en una clase, la red podría aprender "si pita, es ⏳ preictal" (un atajo). La muesca quita esa frecuencia
y deja el resto casi igual, en LAS DOS clases del niño, para que el pitido no pueda delatar nada.

Es el mismo tipo de filtro que el notch de 60 Hz de F02.02 (senal/filtrado.py), pero más estrecho
(ANCHO_AGUJA_HZ) y causal, como en la demo.
"""

import numpy as np
from scipy.signal import iirnotch, sosfilt, sosfilt_zi, tf2sos

ANCHO_AGUJA_HZ = 0.5     # anchura de cada muesca: más estrecha que una aguja (< 1 Hz, F02.02.CHB) y sin tocar al vecino


def disenar_muescas(frecuencias_hz, fs, ancho_hz=ANCHO_AGUJA_HZ):
    """Receta (formato sos) de una muesca por aguja, encadenadas. None si no hay agujas.

    Q (calidad) = frecuencia / anchura: una aguja a 16 Hz con 0,5 Hz de ancho -> Q = 32.
    """
    secciones = [tf2sos(*iirnotch(f, f / ancho_hz, fs=fs)) for f in frecuencias_hz if 0 < f < fs / 2]
    return np.vstack(secciones) if secciones else None


def quitar_agujas(senal, fs, frecuencias_hz, ancho_hz=ANCHO_AGUJA_HZ):
    """Aplica las muescas a una señal (canales x muestras), de forma causal y sin salto al arrancar.

    Parámetros:
        senal: matriz (canales x muestras) en µV. fs: Hz. frecuencias_hz: lista de agujas (p. ej. [16.0, 32.0]).
    Devuelve:
        Matriz float32 con las agujas quitadas (la misma si la lista está vacía).
    """
    senal = np.asarray(senal, dtype=np.float64)
    sos = disenar_muescas(frecuencias_hz, fs, ancho_hz)
    if sos is None:
        return senal.astype(np.float32)
    zi = sosfilt_zi(sos)[:, None, :] * senal[:, 0][None, :, None]
    filtrada, _ = sosfilt(sos, senal, axis=-1, zi=zi)
    return filtrada.astype(np.float32)
