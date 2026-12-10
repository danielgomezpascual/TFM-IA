"""
Ausencias debilitadas: copias de las ausencias de entrenamiento con menos cambio respecto al fondo.

Motivo para cambiar: que cambie cómo se fabrican las ausencias "débiles" para aprender.

En sencillo: en log-amplitud, una ausencia es "el fondo + un cambio" (sobre todo a 3 Hz). Si el cambio se multiplica
por 0,5, la subida queda en su raíz (×16 -> ×4): una ausencia como las de aaaaafcf. El modelo ve así ausencias fuertes
y flojas y aprende que también cuentan las flojas.

    debil = fondo + factor × (ausencia − fondo)          (en log-amplitud, segundo a segundo, canal a canal)

El fondo es la mediana de la log-FFT de los clips de su sesión (sin mirar etiquetas).
"""

import numpy as np
import pandas as pd


def fondo_por_sesion(lfft, sesiones):
    """{sesión: log-FFT mediana (16, 40)} de todos sus clips y segundos. lfft: (clips, pasos, 16, 40)."""
    sesiones = np.asarray(sesiones)
    salida = {}
    for s, pos in pd.Series(sesiones).groupby(sesiones).indices.items():
        x = np.asarray(lfft[pos], dtype=np.float32)
        salida[s] = np.nanmedian(x.reshape(-1, *x.shape[2:]), axis=0)
    return salida


def debilitar(lfft, sesiones, fondos, factor):
    """Copias de los clips con el cambio respecto al fondo de su sesión multiplicado por `factor` (0-1)."""
    x = np.asarray(lfft, dtype=np.float32)
    f = np.stack([fondos[s] for s in np.asarray(sesiones)])[:, None]          # (clips, 1, 16, 40)
    return (f + factor * (x - f)).astype(np.float16)
