"""
Leer un EDF ENTERO de 🏥 TUSZ y dejarlo limpio exactamente como F02.02.TUSZ, pero con los 16 canales comunes.

Motivo para cambiar: que cambie qué se guarda de la señal de los pacientes con ausencias.

Por qué hay que volver a leer los EDF: F02.02.TUSZ solo guardó la señal de las crisis y la del 💤 a más de 5 min de
ellas. El 💤 que hay ENTRE las ausencias (a 1-5 min) no está en disco, y es justo el que hace falta aquí.

    EDF ──► F02.02 (montaje TCP, µV, 256 Hz, 0,5-40 Hz + notch, filtro causal) ──► 16 canales comunes (F02.05)
        ──► senales/<split>/<fichero>.npy (16 × muestras, float16, µV, sin normalizar)

Se guarda la señal (no solo los clips) para poder cambiar la duración o el salto de los clips sin volver a leer los EDF.
Son las mismas funciones de la Fase 2 (senal/preprocesado.py, adaptador/canales.py): el modelo ve lo mismo que en el
resto del TFM.
"""

import numpy as np

from tfm_comun.adaptador.canales import elegir_canales, indices_canales
from tfm_comun.dataset.tusz.edf import leer_edf
from tfm_comun.senal.preprocesado import preprocesar_raw
from tfm_comun.senal.senales import guardar_tramo

CORPUS = 'tusz'


def ruta_relativa_fichero(split, fichero):
    """Dónde se guarda la señal (y los clips) de un fichero: '<split>/<fichero>.npy'."""
    return f'{split}/{fichero}.npy'


def limpiar_edf(ruta_edf):
    """La señal limpia de un EDF entero, en los 16 canales comunes.

    Devuelve: (senal, canales_validos, fs_original): matriz (16 × muestras a 256 Hz) en µV (float32), cuántos de los
        16 canales se pudieron formar y la frecuencia original del EDF.
    """
    raw = leer_edf(ruta_edf)
    senal, validos = preprocesar_raw(raw)
    comunes = elegir_canales(senal, CORPUS)
    return comunes, int(np.asarray(validos)[indices_canales(CORPUS)].sum()), float(raw.info['sfreq'])


def guardar_senal(ruta, senal):
    """Guarda la señal en float16 de forma segura (senal/senales.guardar_tramo). Devuelve la fracción recortada."""
    return guardar_tramo(ruta, senal)
