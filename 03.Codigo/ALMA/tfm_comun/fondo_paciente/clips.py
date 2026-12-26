"""El fondo de cada clip: el de su fichero en el momento en que empieza. Se guarda junto a sus clips.

Motivo para cambiar: que cambie cómo se asigna un fondo a cada clip o cómo se guarda.

En sencillo: cada clip sabe en qué fichero está y en qué segundo empieza (inicio del tramo + desde dónde, dentro del
tramo). Se coge la fila del fondo de ese fichero calculada justo antes. Si no hay historia (el clip está al principio
del fichero), se usa el fondo global de 🔵 train.

    fondo_clips/<misma ruta que sus clips de F02.05>     array (clips, 16, 40), float16, en el mismo orden ('fila')

Así se lee igual que los clips (red/clips/carga.cargar_lfft): mismo .npy, misma fila.
"""

import numpy as np

from tfm_comun.adaptador.disco import guardar_clips, cargar_clips


def segundo_en_fichero(filas):
    """En qué segundo del fichero empieza cada clip: inicio del tramo + 'desde_s' (o 'clip_desde_s') dentro de él."""
    desde = filas['clip_desde_s'] if 'clip_desde_s' in filas else filas['desde_s']
    return (filas['inicio_s'] + desde).to_numpy(dtype=float)


def fondo_de_clips(fondos_fichero, segundos, paso_s, fondo_global):
    """El fondo de unos clips de UN fichero: (fondo (clips, canales, frec) float16, máscara de los que usan el global).

    Parámetros:
        fondos_fichero: (pasos, canales, frec) de calculo.fondo_causal(), o None si el fichero no tiene fondo.
        segundos: segundo del fichero en que empieza cada clip. fondo_global: (canales, frec).
    """
    n = len(segundos)
    if fondos_fichero is None or len(fondos_fichero) == 0:
        return np.repeat(np.asarray(fondo_global, dtype=np.float16)[None], n, axis=0), np.ones(n, dtype=bool)
    fila = np.clip((np.asarray(segundos) // paso_s).astype(int), 0, len(fondos_fichero) - 1)
    fondo = np.asarray(fondos_fichero[fila], dtype=np.float32)
    sin_historia = np.isnan(fondo).all(axis=(1, 2))
    fondo[sin_historia] = fondo_global
    return fondo.astype(np.float16), sin_historia


def guardar_fondo_clips(ruta, fondo):
    """Guarda el fondo de los clips de un tramo (mismo formato seguro que los clips: .tmp y renombrar)."""
    guardar_clips(ruta, fondo)


def cargar_fondo(filas, ruta_fondo_clips, progreso=None):
    """El fondo de cada fila, en su orden: float16 (filas, 16, 40). Igual que red/clips/carga.cargar_lfft().

    Parámetros:
        filas: DataFrame con 'ruta_clips' y 'fila'. ruta_fondo_clips: carpeta fondo_clips/ de F02.05.TUSZ.
    """
    filas = filas.reset_index(drop=True)
    grupos = filas.groupby('ruta_clips').indices
    salida = None
    iterable = grupos.items() if progreso is None else progreso(grupos.items(), total=len(grupos))
    for ruta, posiciones in iterable:
        fondo = cargar_clips(ruta_fondo_clips / ruta, filas['fila'].to_numpy()[posiciones])
        if salida is None:
            salida = np.empty((len(filas), *fondo.shape[1:]), dtype=np.float16)
        salida[posiciones] = fondo
    return salida if salida is not None else np.empty((0,), dtype=np.float16)
