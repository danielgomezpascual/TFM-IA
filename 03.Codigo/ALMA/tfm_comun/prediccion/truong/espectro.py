"""
El dibujo que ve la red: tiempo x frecuencia de cada canal, como en el código de Truong.

Motivo para cambiar: que cambie cómo se dibuja una ventana.

Cada columna es la fuerza de cada frecuencia en 1 s de EEG, y se avanza medio segundo: 59 columnas en 30 s.
La fuerza va en log10 (una escala que comprime) y lo que queda por debajo de 1 se pone a 0, como hace él.
"""

import numpy as np
from scipy.fft import rfft

from tfm_comun.prediccion.truong import parametros as P

_FRECUENCIAS = np.concatenate([np.arange(a, b) for a, b in P.BINS_HZ])                                            # 114
_CAMPANA = np.sin(np.pi / P.TROZO_MUESTRAS * (np.arange(P.TROZO_MUESTRAS) + 0.5)).astype(np.float32)   # la ventana "coseno" de su librería


def dibujar(trozos):
    """trozos: float32 (ventanas, canales, 7680) en µV a 256 Hz. Devuelve uint8 (ventanas, canales, 59, 114)."""
    columnas = np.lib.stride_tricks.sliding_window_view(trozos, P.TROZO_MUESTRAS, axis=-1)[:, :, ::P.SALTO_MUESTRAS]
    fuerza = np.abs(rfft(columnas * _CAMPANA, axis=-1, workers=-1)[..., _FRECUENCIAS])
    logaritmo = np.maximum(np.log10(fuerza + 1e-6), 0)
    return np.clip(np.rint(logaritmo / P.PASO_GUARDADO), 0, 255).astype(np.uint8)
