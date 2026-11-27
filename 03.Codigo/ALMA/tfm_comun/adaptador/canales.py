"""Los 16 canales bipolares comunes: de qué filas del .npy de F02.02 salen en cada corpus.

Motivo para cambiar: que cambien los canales que ve la red.

    🏥 TUSZ:    F02.02.TUSZ guarda los 22 canales TCP. Se cogen los 16 comunes (fuera la cadena central:
                A1-T3, T3-C3, C3-CZ, CZ-C4, C4-T4, T4-A2). Así desaparecen A1-T3 y T4-A2, que quedaban a 0 en
                los ficheros sin orejas (F02.04.TUSZ, atajo H1).
    🧒 CHB-MIT: F02.02.CHB ya guarda solo los 16, en el mismo orden. Se cogen todos.

Los 16, en el orden de CANALES_BIPOLARES_COMUNES (tfm_comun/dataset/canales.py): cadenas temporales izquierda y
derecha y parasagitales izquierda y derecha.
"""

import numpy as np

from tfm_comun.dataset.canales import CANALES_BIPOLARES_COMUNES
from tfm_comun.senal.montaje import CANALES_TCP


def indices_canales(corpus):
    """Filas del .npy de F02.02 que son los 16 canales comunes, en el orden de CANALES_BIPOLARES_COMUNES.

    Ejemplo: indices_canales('tusz') -> [0, 1, 2, 3, 4, 5, 6, 7, 14, 15, ...] (salta las 6 de la cadena central)
             indices_canales('chbmit') -> [0, 1, ..., 15]
    """
    if corpus == 'tusz':
        return [CANALES_TCP.index(c) for c in CANALES_BIPOLARES_COMUNES]
    if corpus == 'chbmit':
        return list(range(len(CANALES_BIPOLARES_COMUNES)))
    raise ValueError(f'Corpus {corpus!r} desconocido.')


def elegir_canales(senal, corpus):
    """Los 16 canales comunes de una señal de F02.02, en float32 (para operar sin perder precisión).

    Parámetros:
        senal: matriz (canales x muestras) tal como sale de cargar_tramo() (22 en TUSZ, 16 en CHB-MIT).
    Devuelve:
        Matriz (16 x muestras), float32, en µV.
    """
    return np.asarray(senal[indices_canales(corpus)], dtype=np.float32)


def validos_comunes(mascara_canales, corpus):
    """Cuántos de los 16 canales comunes se pudieron formar, a partir de la máscara de senales_<corpus>.csv.

    mascara_canales: texto con un 1 o un 0 por canal guardado (p. ej. '1111111111111111111111'), o NaN si no hay
    (CHB-MIT: los 16 se forman siempre). Devuelve un número de 0 a 16.
    """
    if not isinstance(mascara_canales, str):
        return len(CANALES_BIPOLARES_COMUNES)
    bits = [c == '1' for c in mascara_canales if c in '01']
    return int(sum(bits[i] for i in indices_canales(corpus) if i < len(bits)))
