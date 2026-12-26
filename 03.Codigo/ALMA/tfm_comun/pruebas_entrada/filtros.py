"""
El filtro de cada receta: la banda de hoy (0,5-40 Hz) o la ancha (0,5-100 Hz).

Motivo para cambiar: que cambie qué filtro corresponde a cada banda.

No se escribe ningún filtro nuevo: se usan los dos que ya existen en el TFM, para no tocar el de la detección y la demo.
    'estrecha' -> senal/filtrado.py filtrar(): el de F02.02 (0,5-40 Hz + muesca en 60 Hz).
    'ancha'    -> clasificacion/clip_ancho.py filtrar_ancho(): el de F05.04.TUSZ (0,5-100 Hz + muescas en 60 y 120 Hz).
Los dos son Butterworth de orden 4, causales y con estado inicial (sin salto al arrancar).
Si F02.04.CHB pidió quitar una aguja (un pitido de máquina) a un niño, se quita también, como en F02.05.
"""

import numpy as np

from tfm_comun.adaptador.agujas import quitar_agujas
from tfm_comun.clasificacion.clip_ancho import filtrar_ancho
from tfm_comun.senal.filtrado import filtrar


def filtrar_banda(senal, fs, banda, validos, agujas_hz=()):
    """La señal (canales x muestras, µV) filtrada con la banda de la receta. float32, canales no válidos a 0."""
    if banda == 'estrecha':
        limpia = filtrar(senal, fs)
    elif banda == 'ancha':
        limpia = filtrar_ancho(senal, fs)
    else:
        raise ValueError(f'banda {banda!r} desconocida: usa estrecha o ancha')
    if len(agujas_hz):
        limpia = quitar_agujas(limpia, fs, agujas_hz)
    limpia = np.asarray(limpia, dtype=np.float32)
    limpia[~np.asarray(validos, dtype=bool)] = 0.0
    return limpia
