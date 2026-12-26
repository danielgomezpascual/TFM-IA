"""El adaptador aplicado a UNA ventana cualquiera de un EDF, para verla en el visor (no guarda nada).

Motivo para cambiar: que cambie cómo se prepara una ventana suelta para enseñarla.

Los pasos son los mismos que en F02.02 + F02.05 y con las MISMAS funciones, así que si cambia el adaptador, el visor
cambia solo:
    preprocesar_raw() (256 Hz, 0,5-40 Hz, notch 60 Hz) -> elegir_canales() (16) -> quitar_agujas() -> log_fft_clips()

Lo que puede diferir un poco del .npy guardado: aquí los segundos se cuentan desde el inicio de la ventana y en F02.05
desde el inicio de cada clip, y el filtro arranca en otro punto del fichero.
"""

import json

import numpy as np

from tfm_comun.adaptador.agujas import quitar_agujas
from tfm_comun.adaptador.canales import elegir_canales
from tfm_comun.adaptador.log_fft import log_fft_clips
from tfm_comun.entorno.rutas import carpeta_corpus
from tfm_comun.senal.remuestreo import FS_OBJETIVO


def agujas_de(corpus, paciente):
    """Agujas (Hz) que F02.05 le quita a un paciente, leídas de su configuración. Lista vacía si no tiene ninguna."""
    ruta = carpeta_corpus(2, corpus) / '05_adaptador' / f'configuracion_{corpus}.json'
    assert ruta.exists(), f'No está {ruta}. Ejecuta antes F02.05 con CORPUS = {corpus!r}.'
    return json.loads(ruta.read_text(encoding='utf-8')).get('agujas_hz', {}).get(paciente, [])


def adaptar_ventana(senal_limpia, corpus, quitar_s, duracion_s, agujas_hz=()):
    """Pasa una ventana ya preprocesada por el adaptador.

    Parámetros:
        senal_limpia: salida de preprocesar_raw() del corpus (22 o 16 canales, a 256 Hz, en µV), con el margen delante.
        quitar_s: segundos de margen que sobran al principio. duracion_s: segundos de la ventana.
        agujas_hz: frecuencias que hay que quitar a este paciente (agujas_de()).
    Devuelve:
        (senal, lfft): la señal de los 16 canales (µV) y su log-FFT (segundos, 16, 40), SIN normalizar.
    """
    senal = quitar_agujas(elegir_canales(senal_limpia, corpus), FS_OBJETIVO, agujas_hz)
    desde = int(round(quitar_s * FS_OBJETIVO))
    senal = senal[:, desde:desde + int(round(duracion_s * FS_OBJETIVO))]
    segundos = senal.shape[1] / FS_OBJETIVO
    return senal, np.asarray(log_fft_clips(senal[None], FS_OBJETIVO, [segundos])[0], dtype=np.float32)
