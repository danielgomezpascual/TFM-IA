"""
La señal ENTERA de cada fichero (guardada por F03.14.TUSZ) cortada en clips de 4 s que empiezan cada 2 s, con sus 160
medidas: lo que necesita el detector de ausencias para recorrer el fichero de principio a fin.

Motivo para cambiar: que cambie cómo se cortan los ficheros enteros para el detector de ausencias.

En sencillo: en F03.14.TUSZ se cortaron clips solo donde hacía falta para aprender (ausencias, 💤 a más de 60 s...).
En continuo se corta TODO, sin saltarse nada, desde el segundo 10 (antes, el filtro aún está arrancando) hasta el final.
Son las mismas funciones de F03.14 y F03.15 (rejilla.inicios, clips.clips_de_senal, medidas_de_clips): el modelo ve
lo mismo que vio al aprender.

    senales/<split>/<fichero>.npy (16 × muestras, µV) ──► clips de 4 s cada 2 s ──► log-FFT ──► 160 medidas por clip
"""

import numpy as np
import pandas as pd

from tfm_comun.deteccion.ausencias import parametros as PA
from tfm_comun.deteccion.ausencias.clips import clips_de_senal
from tfm_comun.deteccion.ausencias.rejilla import inicios
from tfm_comun.linea_base.medidas_clip import medidas_de_clips
from tfm_comun.senal.remuestreo import FS_OBJETIVO

COLUMNAS = ['split', 'patient', 'file', 'clip_desde_s', 'pico_uv']


def lfft_fichero(senal, fs=FS_OBJETIVO):
    """Los clips de UN fichero entero: (inicios en segundos, log-FFT (clips, 4, 16, 40) float16, picos en µV).

    Lo que lee la red de la rama (F03.17.TUSZ); las medidas de XGBoost salen de aquí (clips_fichero).
    """
    duracion = np.asarray(senal).shape[1] / fs
    desde = inicios(PA.DESCARTE_INICIO_S, duracion, PA.CLIP_S, PA.SALTO_S)
    lfft, picos = clips_de_senal(senal, desde, PA.CLIP_S, fs)
    return desde, lfft, picos


def clips_fichero(senal, normalizacion, fs=FS_OBJETIVO):
    """Los clips de UN fichero entero: (inicios en segundos, picos en µV, medidas (clips, 160) float32)."""
    desde, lfft, picos = lfft_fichero(senal, fs)
    return desde, picos, medidas_de_clips(lfft, normalizacion)


def clips_ficheros(ficheros, carpeta_senales, normalizacion, progreso=None):
    """Todos los ficheros. ficheros: tabla con 'split', 'patient', 'file' y 'ruta' (de ficheros_ausencias_tusz.csv).

    Devuelve: (tabla, medidas): una fila por clip (COLUMNAS), ordenada por fichero y tiempo, y sus medidas en el
    mismo orden.
    """
    tablas, medidas = [], []
    filas = list(ficheros.sort_values('file').itertuples(index=False))
    for f in (filas if progreso is None else progreso(filas)):
        desde, picos, x = clips_fichero(np.load(carpeta_senales / f.ruta), normalizacion)
        tablas.append(pd.DataFrame({'split': f.split, 'patient': f.patient, 'file': f.file, 'clip_desde_s': desde,
                                    'pico_uv': picos}))
        medidas.append(x)
    if not tablas:
        return pd.DataFrame(columns=COLUMNAS), np.zeros((0, 160), dtype=np.float32)
    return pd.concat(tablas, ignore_index=True)[COLUMNAS], np.concatenate(medidas).astype(np.float32)


def lfft_ficheros(ficheros, carpeta_senales, progreso=None):
    """Como clips_ficheros(), pero con la log-FFT de cada clip (para la red, F03.17.TUSZ): (tabla, lfft float16)."""
    tablas, partes = [], []
    filas = list(ficheros.sort_values('file').itertuples(index=False))
    for f in (filas if progreso is None else progreso(filas)):
        desde, lfft, picos = lfft_fichero(np.load(carpeta_senales / f.ruta))
        tablas.append(pd.DataFrame({'split': f.split, 'patient': f.patient, 'file': f.file, 'clip_desde_s': desde,
                                    'pico_uv': picos}))
        partes.append(np.asarray(lfft, dtype=np.float16))
    return pd.concat(tablas, ignore_index=True)[COLUMNAS], np.concatenate(partes)
