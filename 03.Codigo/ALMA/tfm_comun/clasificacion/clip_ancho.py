"""Volver a leer del EDF el clip de una crisis con un filtro ANCHO (0,5-100 Hz), que deja pasar el músculo (F04.04.TUSZ).

Motivo para cambiar: que cambie cómo se lee o se filtra el clip ancho.

Por qué hace falta: la señal guardada en F02.02.TUSZ está filtrada a 0,5-40 Hz y lo que había por encima ya no existe.
Para ver las frecuencias altas hay que volver al EDF. Solo se lee el clip de 12 s de cada crisis (el mismo de F04.01),
con 10 s antes para que el filtro arranque "caliente".

La cadena es la de F02.02 (senal/preprocesado.py) con otro filtro:
    EDF ──► montaje TCP (22) ──► µV ──► 256 Hz ──► filtro 0,5-100 Hz + muescas 60 y 120 Hz ──► 16 canales comunes ──► clip

El filtro se escribe aquí y no se toca senal/filtrado.py: ese filtro es el de la detección y de la demo, y tiene que
seguir siendo el mismo. Es la misma receta (Butterworth de orden 4, causal, con estado inicial), solo cambian las cifras.
"""

import numpy as np
from scipy.signal import butter, iirnotch, sosfilt, sosfilt_zi, tf2sos

from tfm_comun.adaptador.canales import indices_canales
from tfm_comun.clasificacion.parametros import (BANDA_ANCHA_HZ, CALENTAR_FILTRO_S, CALIDAD_NOTCH_ANCHO, NOTCHES_ANCHOS_HZ,
                                                ORDEN_BANDA_ANCHA)
from tfm_comun.dataset.tusz.edf import leer_edf
from tfm_comun.senal.montaje import senal_tcp
from tfm_comun.senal.preprocesado import VOLTIOS_A_MICROVOLTIOS
from tfm_comun.senal.remuestreo import FS_OBJETIVO, remuestrear


def inicio_en_edf(id_clip):
    """Segundo del EDF en el que empieza un clip, sacado de su nombre.

    El nombre es <fichero>_<clase>_<inicio del tramo en ms>_<inicio del clip dentro del tramo en ms>
    (senal/senales.py id_tramo() y adaptador/cortes.py id_clip()).
    Ejemplo: 'aaaaaaac_s001_t000_ictal_000036887_000000000' -> 36,887 s
    """
    _, tramo_ms, clip_ms = id_clip.rsplit('_', 2)
    return (int(tramo_ms) + int(clip_ms)) / 1000


def disenar_filtro_ancho(fs):
    """Receta del filtro ancho: paso banda 0,5-100 Hz (Butterworth de orden 4) + una muesca en 60 y otra en 120 Hz."""
    partes = [butter(ORDEN_BANDA_ANCHA, BANDA_ANCHA_HZ, btype='bandpass', fs=fs, output='sos')]
    partes += [tf2sos(*iirnotch(f, CALIDAD_NOTCH_ANCHO, fs=fs)) for f in NOTCHES_ANCHOS_HZ if f < fs / 2]
    return np.vstack(partes)


def filtrar_ancho(senal, fs):
    """Filtra (canales x muestras) con el filtro ancho, de forma causal y con estado inicial (sin salto al arrancar)."""
    senal = np.asarray(senal, dtype=np.float64)
    sos = disenar_filtro_ancho(fs)
    zi = sosfilt_zi(sos)[:, None, :] * senal[:, 0][None, :, None]
    filtrada, _ = sosfilt(sos, senal, axis=-1, zi=zi)
    return filtrada


def leer_clip_ancho(ruta_edf, inicio_s, clip_s, segundos_validos):
    """El clip de una crisis, con el filtro ancho: solo sus segundos reales (sin relleno).

    Parámetros:
        ruta_edf: el EDF de la crisis. inicio_s: segundo del EDF en el que empieza el clip (inicio_en_edf()).
        clip_s: duración del clip (12). segundos_validos: segundos reales del clip (F04.01; menos de 12 si la crisis es corta).

    Devuelve:
        (clip, ficha):
            clip: float32 (16, muestras) a 256 Hz, en µV; los canales que no se pudieron formar van con NaN.
            ficha: fs_original (frecuencia del equipo), canales_validos (de 16) y segundos_leidos.
    """
    raw = leer_edf(ruta_edf, max(0.0, inicio_s - CALENTAR_FILTRO_S), inicio_s + clip_s + 1)
    fs = raw.info['sfreq']
    leido_desde_s = raw.first_samp / fs

    # 1) La cadena de F02.02, con el filtro ancho
    tcp, validos = senal_tcp(raw)
    senal = filtrar_ancho(remuestrear(tcp * VOLTIOS_A_MICROVOLTIOS, fs), FS_OBJETIVO)

    # 2) Los 16 canales comunes (los de la red y XGBoost)
    filas = indices_canales('tusz')
    senal, validos = senal[filas], np.asarray(validos)[filas]

    # 3) El clip: solo los segundos reales
    a = int(round((inicio_s - leido_desde_s) * FS_OBJETIVO))
    n = int(round(min(segundos_validos, clip_s) * FS_OBJETIVO))
    clip = senal[:, a:a + n].astype(np.float32)
    clip[~validos] = np.nan
    return clip, {'fs_original': float(fs), 'canales_validos': int(validos.sum()),
                  'segundos_leidos': round(clip.shape[1] / FS_OBJETIVO, 3)}
