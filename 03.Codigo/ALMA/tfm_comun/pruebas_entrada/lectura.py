"""
Leer un trozo de un EDF con TODOS los canales y SIN filtrar, a 256 Hz, en µV.

Motivo para cambiar: que cambie cómo se lee un EDF o en qué formato sale.

En sencillo: es la primera parte de la limpieza de F02.02 (montaje, µV, 256 Hz) sin el filtro. El filtro se pone
después (filtros.py), dos veces: una con la banda de hoy (0,5-40 Hz) y otra con la ancha (0,5-100 Hz).

    🏥 TUSZ:    EDF referencial ──► montaje TCP (22 canales) ──► µV ──► 256 Hz
    🧒 CHB-MIT: EDF bipolar ──► los 18 canales (16 comunes + FZ-CZ, CZ-PZ) ──► µV ──► 256 Hz (ya lo está)

Los canales que no se pueden formar quedan a 0 y marcados como no válidos (como en F02.02).
"""

import numpy as np

from tfm_comun.pruebas_entrada.canales import bipolares_chbmit, canales_todos
from tfm_comun.pruebas_entrada.parametros import CALENTAR_S
from tfm_comun.dataset.chbmit.edf import leer_edf as leer_edf_chbmit
from tfm_comun.dataset.tusz.edf import leer_edf as leer_edf_tusz
from tfm_comun.senal.montaje import senal_tcp
from tfm_comun.senal.preprocesado import VOLTIOS_A_MICROVOLTIOS
from tfm_comun.senal.remuestreo import FS_OBJETIVO, remuestrear

FS = FS_OBJETIVO   # la lectura siempre sale a 256 Hz


def leer_trozo(corpus, ruta_edf, desde_s, hasta_s, calentar_s=CALENTAR_S):
    """Un trozo de EDF listo para filtrar.

    Parámetros:
        corpus: 'tusz' o 'chbmit'. ruta_edf: el .edf.
        desde_s, hasta_s: segundos del EDF que hacen falta (los clips). Se leen además calentar_s antes (si los hay)
            para que el filtro arranque caliente, y 1 s después por si acaso.
    Devuelve:
        (senal, validos, leido_desde_s):
            senal: float64 (canales x muestras) a 256 Hz en µV, con canales_todos(corpus) en ese orden.
            validos: un booleano por canal (False = no se pudo formar; va a 0).
            leido_desde_s: segundo del EDF en que empieza `senal`.
    """
    inicio = max(0.0, desde_s - calentar_s)
    if corpus == 'tusz':
        raw = leer_edf_tusz(ruta_edf, inicio, hasta_s + 1)
        fs = raw.info['sfreq']
        tcp, validos = senal_tcp(raw)
        senal = tcp * VOLTIOS_A_MICROVOLTIOS
    elif corpus == 'chbmit':
        raw = leer_edf_chbmit(ruta_edf, inicio, hasta_s + 1)
        fs = raw.info['sfreq']
        senal, validos = bipolares_chbmit(raw, canales_todos('chbmit'))
        senal = np.nan_to_num(senal * VOLTIOS_A_MICROVOLTIOS, nan=0.0)
    else:
        raise ValueError(f'Corpus {corpus!r} desconocido.')
    senal = np.asarray(remuestrear(senal, fs), dtype=np.float64)
    validos = np.asarray(validos, dtype=bool)
    senal[~validos] = 0.0
    return senal, validos, raw.first_samp / fs

