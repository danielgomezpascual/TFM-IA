"""
Los clips de 4 s del detector de ausencias SIN volver a leer los EDF: se sacan de los clips de 12 s del continuo.

Motivo para cambiar: que cambie cómo se reconstruyen los clips de 4 s a partir de los de 12 s.

En sencillo: la log-FFT se calcula SEGUNDO A SEGUNDO (adaptador/log_fft.py: una FFT por cada segundo, sin mirar los
vecinos). Los clips de 12 s del continuo (F03.06 y F03.09.TUSZ) son 12 segundos seguidos de esa log-FFT, uno detrás de
otro desde el segundo 10. Si se ponen todos en fila, sale la log-FFT de cada segundo del fichero; y un clip de 4 s que
empieza en t son los segundos t, t+1, t+2 y t+3. Es como un libro en capítulos de 12 páginas: para leer de 4 en 4 no
hace falta volver a imprimirlo.

    clips de 12 s ──► log-FFT de cada segundo (en fila) ──► ventanas de 4 s cada 2 s ──► (n, 4, 16, 40)

Dos diferencias pequeñas:
    - Los clips de 12 s empiezan en el segundo 12 (los cortes van de 12 en 12 desde 0, y el de 0 cae en el arranque del
      filtro). Así que falta el primer clip de 4 s (el del segundo 10): se empieza en el 12. Son 2 s por fichero.
    - Un canal "sin señal" se decide con la energía del clip (12 s o 4 s). Solo afecta a canales casi planos.
F03.18.TUSZ comprueba con los ficheros de F03.16.TUSZ que las notas salen iguales en los mismos clips.
"""

import numpy as np

from tfm_comun.adaptador.log_fft import pasos_reales
from tfm_comun.deteccion.ausencias import parametros as PA
from tfm_comun.deteccion.ausencias.rejilla import inicios


def serie_segundos(lfft12, segundos_validos):
    """La log-FFT de cada segundo del fichero, en fila: (segundos, 16, 40). lfft12: (clips, 12, 16, 40), en orden."""
    reales = pasos_reales(segundos_validos)
    return np.concatenate([lfft12[i, :n] for i, n in enumerate(reales)], axis=0)


def clips_cortos(serie, desde_s, clip_s=PA.CLIP_S, salto_s=PA.SALTO_S):
    """Los clips de 4 s cada 2 s de una serie de segundos que empieza en desde_s: (inicios en s, lfft (n, 4, 16, 40))."""
    desde = inicios(desde_s, desde_s + len(serie), clip_s, salto_s)
    if len(desde) == 0:
        return desde, np.zeros((0, int(clip_s), *serie.shape[1:]), dtype=serie.dtype)
    pos = np.round(np.asarray(desde) - desde_s).astype(int)
    ventanas = np.lib.stride_tricks.sliding_window_view(serie, int(clip_s), axis=0)       # (segundos-3, 16, 40, 4)
    return desde, np.ascontiguousarray(np.moveaxis(ventanas[pos], -1, 1))


def clips_cortos_fichero(clips12, carpeta_clips12):
    """Los clips de 4 s de UN fichero a partir de sus clips de 12 s (tabla de un solo fichero, en orden de tiempo).

    Devuelve: (inicios en segundos del fichero, lfft (n, 4, 16, 40) float16).
    """
    c = clips12.sort_values('clip_desde_s')
    datos = np.load(carpeta_clips12 / c.ruta_clips.iloc[0], mmap_mode='r')
    lfft12 = np.asarray(datos[c.fila.to_numpy()])
    serie = serie_segundos(lfft12, c.segundos_validos.to_numpy())
    return clips_cortos(serie, float(c.clip_desde_s.iloc[0]))
