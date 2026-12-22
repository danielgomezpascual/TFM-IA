"""
La cadena de preprocesado aplicada a un EDF de 🧒 CHB-MIT (la pareja de preprocesar_raw() de 🏥 TUSZ).

Motivo para cambiar: que cambie qué canales de CHB-MIT entran en la cadena.
La cadena en sí (remuestreo y filtro) NO está aquí: es la de tfm_comun/senal/preprocesado.py, la misma
para los dos corpus y para la demo. Aquí solo se le da la señal de CHB-MIT en el formato que espera.

    EDF de CHB-MIT ──► 16 canales bipolares comunes (canales_comunes) ──► µV ──► preprocesar()
                                                                             (256 Hz + filtro 0,5-40 Hz + notch 60 Hz)

Diferencias con TUSZ, en sencillo:
    - TUSZ viene en referencial (cada electrodo contra una referencia) y hay que montar el bipolar restando.
      CHB-MIT ya viene casi siempre en bipolar: solo hay que COGER los 16 canales comunes. Los 3 EDF de chb12
      en referencial se montan restando, dentro de canales_comunes().
    - CHB-MIT ya está a 256 Hz: el remuestreo no cambia nada (remuestrear() devuelve la señal tal cual).
    - Los 16 canales siempre existen (F01.01.CHB lo comprobó), así que todos son válidos.

Imagen: fase_02_preparacion/chbmit/img/cadena_preprocesado_chbmit.png
"""

import numpy as np

from tfm_comun.dataset.chbmit.canales import CANALES_COMUNES_CHBMIT
from tfm_comun.dataset.chbmit.tramo import canales_comunes
from tfm_comun.senal.preprocesado import VOLTIOS_A_MICROVOLTIOS, preprocesar


def preprocesar_raw(raw):
    """La cadena completa sobre un EDF de CHB-MIT ya leído: 16 canales comunes -> µV -> 256 Hz -> filtro.

    Qué hace:
        1. Saca los 16 canales bipolares comunes con TUSZ (canales_comunes, de dataset/chbmit/tramo.py).
        2. Los pasa de voltios a µV (x 10⁶).
        3. Llama a preprocesar() (senal/preprocesado.py): la MISMA cadena que TUSZ y la demo.

    Parámetros:
        raw: mne.io.Raw de CHB-MIT, leído con leer_edf() (dataset/chbmit/edf.py).

    Devuelve:
        (senal, canales_validos): matriz (16 x muestras a 256 Hz) en µV, en el orden de CANALES_COMUNES_CHBMIT,
        y 16 booleanos (todos True: en CHB-MIT los 16 canales se pueden formar siempre).

    Imagen: fase_02_preparacion/chbmit/img/cadena_preprocesado_chbmit.png
    """
    validos = np.ones(len(CANALES_COMUNES_CHBMIT), dtype=bool)
    senal_uv = canales_comunes(raw) * VOLTIOS_A_MICROVOLTIOS
    return preprocesar(senal_uv, raw.info['sfreq'], validos), validos
