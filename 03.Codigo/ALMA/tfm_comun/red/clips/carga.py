"""Leer de disco los clips de unas filas del reparto, en el mismo orden que las filas.

Motivo para cambiar: que cambie cómo se leen los .npy de F02.05 (o se guarden de otra forma).

En sencillo: F02.05 guardó un .npy por tramo con todos sus clips (adaptador/disco.py). Cada fila del reparto dice
en qué .npy está su clip ('ruta_clips') y en qué fila ('fila'). Aquí se abre cada .npy UNA vez, se cogen las filas
que hacen falta y se colocan en su sitio. Es como ir a la biblioteca con una lista: se va estantería por estantería,
no libro por libro.
"""

import numpy as np

from tfm_comun.adaptador.disco import cargar_clips


def cargar_lfft(filas, ruta_clips, progreso=None):
    """Los clips de las filas, en su orden: array float16 (filas, pasos, 16, 40), sin normalizar (NaN en el relleno).

    Parámetros:
        filas: DataFrame con 'ruta_clips' y 'fila'.  ruta_clips: carpeta clips/ de F02.05 (entorno/rutas.ruta_clips).
        progreso: opcional, una función que envuelve un iterable (p. ej. tqdm) para ver el avance.
    """
    filas = filas.reset_index(drop=True)
    grupos = filas.groupby('ruta_clips').indices          # ruta -> posiciones en filas
    salida = None
    iterable = grupos.items() if progreso is None else progreso(grupos.items(), total=len(grupos))
    for ruta, posiciones in iterable:
        lfft = cargar_clips(ruta_clips / ruta, filas['fila'].to_numpy()[posiciones])
        if salida is None:
            salida = np.empty((len(filas), *lfft.shape[1:]), dtype=np.float16)
        salida[posiciones] = lfft
    return salida if salida is not None else np.empty((0,), dtype=np.float16)
