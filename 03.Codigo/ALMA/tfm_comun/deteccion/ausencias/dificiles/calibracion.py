"""
Cada paciente frente a sí mismo: a las medidas de cada clip se les resta lo NORMAL de su sesión.

Motivo para cambiar: que cambie cómo se calcula o se aplica lo "normal" de cada sesión.

En sencillo, como la tensión: un 14 es alto para quien suele tener 11, y normal para quien suele tener 14. Las medidas
del EEG están en log-amplitud: restar la mediana de la sesión es dividir por su amplitud habitual. Así una ausencia
débil que sube ×4 sobre SU fondo se parece más a una fuerte que sube ×10 sobre el suyo.

Sin hacer trampa (lección de F03.03): la mediana se calcula con TODOS los clips de la sesión, sin mirar si son crisis o
no (las ausencias son pocos segundos: apenas mueven la mediana). Limitación a contar: se usa la sesión entera, también
lo que viene después; una app usaría los primeros minutos.
"""

import numpy as np
import pandas as pd


def sesion_de(ficheros):
    """La sesión de cada fichero: 'aaaaafcf_s009_t009' -> 'aaaaafcf_s009'."""
    return pd.Series(ficheros).astype(str).str.rsplit('_', n=1).str[0].to_numpy()


def medianas_por_sesion(x, sesiones):
    """{sesión: mediana de cada medida en todos sus clips} (sin mirar etiquetas)."""
    sesiones = np.asarray(sesiones)
    return {s: np.nanmedian(x[pos], axis=0) for s, pos in pd.Series(sesiones).groupby(sesiones).indices.items()}


def restar_sesion(x, sesiones, medianas):
    """Las medidas menos lo normal de su sesión. Todas las sesiones deben estar en `medianas`."""
    sesiones = np.asarray(sesiones)
    faltan = set(sesiones) - set(medianas)
    assert not faltan, f'Sesiones sin mediana: {sorted(faltan)[:5]}...'
    base = np.stack([medianas[s] for s in sesiones]) if len(sesiones) else np.zeros_like(x)
    return (np.asarray(x, dtype=np.float32) - base).astype(np.float32)
