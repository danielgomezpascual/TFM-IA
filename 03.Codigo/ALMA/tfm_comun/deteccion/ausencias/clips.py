"""
De la señal limpia (16 canales, 256 Hz) a los clips cortos: la log-FFT de cada segundo, como F02.05, sin normalizar.

Motivo para cambiar: que cambie cómo se convierte un trozo de señal en la entrada del modelo.

Es la misma cuenta que el adaptador (adaptador/cortes.cortar y adaptador/log_fft.log_fft_clips). Solo cambia el
tamaño: clips de 4 s (4 pasos de 1 s) en vez de 12 s, y sin relleno (todos los clips son completos).

    señal (16 × muestras) ──► clips (n, 16, 4 × 256) ──► log-FFT de cada segundo ──► (n, 4, 16, 40) float16
"""

import numpy as np
import pandas as pd

from tfm_comun.adaptador.cortes import cortar
from tfm_comun.adaptador.log_fft import log_fft_clips, picos_uv
from tfm_comun.adaptador.parametros import UMBRAL_PICO_UV, UMBRAL_PLANO_UV
from tfm_comun.senal.remuestreo import FS_OBJETIVO


def clips_de_senal(senal, desde_s, clip_s, fs=FS_OBJETIVO):
    """Los clips de una señal que empiezan en desde_s (segundos DENTRO de la señal).

    Parámetros:
        senal: matriz (16 × muestras) en µV (la de senal.limpiar_edf o un tramo de F02.02 con sus 16 canales).
        desde_s: inicios de los clips. clip_s: duración (4 s).
    Devuelve:
        (lfft, picos): lfft float16 (n, pasos, 16, 40) sin normalizar; picos: µV más alto de cada clip.
    """
    desde = np.asarray(desde_s, dtype=float)
    if len(desde) == 0:
        return np.zeros((0, int(clip_s), senal.shape[0], 40), dtype=np.float16), np.zeros(0)
    cortes = pd.DataFrame({'desde_s': desde, 'segundos_validos': np.full(len(desde), float(clip_s))})
    trozos = cortar(np.asarray(senal, dtype=np.float32), fs, cortes, clip_s)
    return log_fft_clips(trozos, fs, cortes.segundos_validos), picos_uv(trozos, fs, cortes.segundos_validos)


def marcas(picos):
    """Marcas de cada clip (no se tira nada: se decide al entrenar). 'encima_umbral': algún valor > 1.000 µV
    (casi seguro artefacto). 'plano': ningún valor llega a 10 µV (equipo desconectado). Los umbrales son los de F02.05."""
    picos = np.asarray(picos, dtype=float)
    return {'encima_umbral': picos > UMBRAL_PICO_UV, 'plano': picos < UMBRAL_PLANO_UV}


def leer_clips(carpeta, tabla):
    """Los clips de las filas de `tabla` (columnas 'ruta_clips' y 'fila'), en el mismo orden: (n, pasos, 16, 40).

    Abre cada .npy una sola vez (mapeado en memoria: solo se lee lo que se pide).
    """
    salida = None
    posiciones = np.arange(len(tabla))
    for ruta, grupo in tabla.assign(_pos=posiciones).groupby('ruta_clips', sort=False):
        datos = np.load(carpeta / ruta, mmap_mode='r')
        trozo = np.asarray(datos[grupo.fila.to_numpy()])
        if salida is None:
            salida = np.empty((len(tabla), *trozo.shape[1:]), dtype=trozo.dtype)
        salida[grupo._pos.to_numpy()] = trozo
    return salida if salida is not None else np.zeros((0, 4, 16, 40), dtype=np.float16)
