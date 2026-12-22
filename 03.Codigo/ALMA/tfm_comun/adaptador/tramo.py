"""El adaptador aplicado a UN tramo: de su .npy de F02.02 a sus clips listos para la red.

Motivo para cambiar: que cambie el ORDEN de los pasos del adaptador (cada paso está en su módulo).

    .npy de F02.02 ──► 16 canales comunes ──► (quitar agujas, si F02.04.CHB lo pidió) ──► cortar en clips
                   ──► log-FFT de cada segundo ──► (clips, pasos, 16, 40) en float16, SIN normalizar (se normaliza al cargar)

Imagen: fase_02_preparacion/img/que_hace_el_adaptador.png
"""

import numpy as np

from tfm_comun.adaptador.agujas import quitar_agujas
from tfm_comun.adaptador.canales import elegir_canales
from tfm_comun.adaptador.cortes import cortar
from tfm_comun.adaptador.log_fft import log_fft_clips, picos_uv, valor_en


VECINAS_HZ = (-3, -2, 2, 3)   # frecuencias de alrededor con las que se compara la aguja (las de ±1 Hz se saltan)


def _nivel_aguja(lfft, fs, agujas_hz):
    """Cuánto sobresale cada aguja de sus frecuencias vecinas, en cada clip (media de sus agujas).

    Es lo que mide el pitido: la aguja MENOS la media de las frecuencias de alrededor (±2 y ±3 Hz), en log10.
    Así no influye ni el volumen del clip ni que una clase tenga más o menos ritmos rápidos en general (que sí es
    EEG): solo el pico estrecho. 0 = no sobresale; positivo = hay pitido. Con la muesca debe quedar en 0 o por debajo.
    (Primera versión, 2026-11-27: medía el nivel de la frecuencia de la aguja frente a la media del canal; tras la
    muesca, ese número reflejaba los ritmos rápidos de alrededor y la comprobación salía peor de lo que era.)
    """
    sobresale = [valor_en(lfft, fs, f) - np.mean([valor_en(lfft, fs, f + d) for d in VECINAS_HZ], axis=0)
                 for f in agujas_hz]
    return np.mean(sobresale, axis=0)


def adaptar_tramo(senal, corpus, fs, cortes, clip_s, agujas_hz=()):
    """Clips de un tramo, listos para la red, y lo que hace falta saber de cada uno.

    Parámetros:
        senal: la matriz del .npy de F02.02 (cargar_tramo()). corpus: 'tusz' o 'chbmit'. fs: Hz (256).
        cortes: tabla de cortes_tramo() (desde_s, segundos_validos de cada clip). clip_s: duración del clip.
        agujas_hz: frecuencias de las agujas de este paciente (vacío = no se toca).

    Devuelve:
        (lfft, picos, agujas_antes, agujas_despues):
            lfft: float16 (clips, pasos, 16, 40), sin normalizar (NaN en el relleno).
            picos: µV más alto de cada clip (sin normalizar, solo su parte real), para marcar artefactos.
            agujas_antes / agujas_despues: cuánto sobresale cada aguja de sus frecuencias vecinas, por clip, sin y con la
            muesca
            (None si el paciente no tiene agujas que quitar). Sirven para comprobar que el pitido ya no delata nada.
    """
    comunes = elegir_canales(senal, corpus)
    antes = despues = None
    if len(agujas_hz):
        sin_muesca = log_fft_clips(cortar(comunes, fs, cortes, clip_s), fs, cortes.segundos_validos)
        antes = _nivel_aguja(sin_muesca, fs, agujas_hz)
        comunes = quitar_agujas(comunes, fs, agujas_hz)
    clips = cortar(comunes, fs, cortes, clip_s)
    lfft = log_fft_clips(clips, fs, cortes.segundos_validos)
    if len(agujas_hz):
        despues = _nivel_aguja(lfft, fs, agujas_hz)
    return lfft, picos_uv(clips, fs, cortes.segundos_validos), antes, despues
