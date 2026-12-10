"""
La nota de la red de la rama (media de las semillas) para muchos clips de 4 s, leyéndolos por partes.

Motivo para cambiar: que cambie cómo se reparten los clips al poner nota.

Igual que red/general/puntuar.py, pero con los clips ya en memoria (un array) en vez de en disco: los clips de 4 s de
un pliegue o de los ficheros enteros caben de sobra.
"""

import numpy as np
import pandas as pd

from tfm_comun.red.clips.en_memoria import ClipsEnMemoria
from tfm_comun.red.general.parametros import LOTE_PUNTUAR
from tfm_comun.red.por_nino.entrenar import puntuar

PARTE = 20000


def notas(redes, lfft, globales, normalizacion, dispositivo, parte=PARTE, segundos=4.0):
    """Nota media (0-1) de las redes para cada clip de lfft (n, pasos, 16, 40), en su orden."""
    salida = np.empty(len(lfft), dtype=np.float32)
    for inicio in range(0, len(lfft), parte):
        trozo = lfft[inicio:inicio + parte]
        filas = pd.DataFrame({'clase': np.zeros(len(trozo)), 'peso': 1.0, 'segundos': segundos, 'patient': 'x'})
        datos = ClipsEnMemoria(trozo, filas, 1.0, normalizacion, dispositivo, en_dispositivo=False, globales=globales)
        todas = np.arange(len(trozo))
        salida[inicio:inicio + len(trozo)] = np.mean([puntuar(r, datos, todas, LOTE_PUNTUAR) for r in redes], axis=0)
    return salida
