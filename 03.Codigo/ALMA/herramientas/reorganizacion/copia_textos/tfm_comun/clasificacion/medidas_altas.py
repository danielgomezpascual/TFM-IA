"""Las medidas de las frecuencias altas de un clip ancho (F04.04.TUSZ): 96 números por crisis y su espectro medio.

Motivo para cambiar: que cambie qué se mide de las frecuencias altas.

En sencillo, con el clip ancho de una crisis (16 canales × hasta 12 s, de clip_ancho.py):
    1. Cada segundo de cada canal se pasa por la FFT: cuánto hay de cada ritmo, de 1 en 1 Hz (como la log-FFT de F02.05,
       pero ahora hasta 128 Hz). En log10.
    2. Por banda (gamma_alta 40-57 Hz, muy_rapida 62-99 Hz) y canal, tres números a lo largo del clip:
         nivel      la media (cuánto músculo hay)
         variacion  la desviación típica entre segundos (si sube y baja o es constante)
         cociente   el nivel de la banda MENOS el de 1-30 Hz (cuánto músculo "para lo que hay de cerebro")
    3. 3 medidas × 2 bandas × 16 canales = 96 números. Orden de las columnas: medida, banda, canal (como F03.02).
Además, el espectro medio de la crisis (media de canales y segundos, 1-110 Hz) para la figura de §5.
"""

import warnings

import numpy as np

from tfm_comun.adaptador.parametros import AMPLITUD_MINIMA, ENERGIA_MINIMA
from tfm_comun.clasificacion.parametros import (BANDA_REFERENCIA_HZ, BANDAS_ALTAS_HZ, FRECUENCIA_MAX_ESPECTRO_HZ,
                                                MEDIDAS_ALTAS)
from tfm_comun.dataset.canales import CANALES_BIPOLARES_COMUNES
from tfm_comun.senal.remuestreo import FS_OBJETIVO


def nombres_medidas_altas(canales=CANALES_BIPOLARES_COMUNES):
    """['nivel_gamma_alta_FP1-F7', ..., 'cociente_muy_rapida_P4-O2']: 96 nombres, en el orden de medidas_altas()."""
    return [f'{m}_{b}_{c}' for m in MEDIDAS_ALTAS for b in BANDAS_ALTAS_HZ for c in canales]


def frecuencias_espectro(fs=FS_OBJETIVO):
    """Las frecuencias del espectro medio que se guarda: 1, 2, ..., 110 Hz."""
    f = np.fft.rfftfreq(int(fs), d=1 / fs)
    return f[(f >= 1 - 1e-9) & (f <= FRECUENCIA_MAX_ESPECTRO_HZ + 1e-9)]


def log_fft_segundos(clip, fs=FS_OBJETIVO):
    """Log10 de la amplitud de la FFT de cada segundo completo: (canales, segundos, frecuencias) y las frecuencias.

    Los canales sin señal (NaN o casi a 0) quedan con NaN, como en la log-FFT de F02.05.
    """
    clip = np.asarray(clip, dtype=np.float64)
    paso = int(fs)
    pasos = clip.shape[1] // paso
    trozos = clip[:, :pasos * paso].reshape(clip.shape[0], pasos, paso)
    with np.errstate(all='ignore'):
        lfft = np.log10(np.maximum(np.abs(np.fft.rfft(trozos, axis=-1)), AMPLITUD_MINIMA))
    energia = np.nansum(trozos ** 2, axis=(1, 2))
    sin_senal = ~np.isfinite(trozos).all(axis=(1, 2)) | (energia <= ENERGIA_MINIMA)
    lfft[sin_senal] = np.nan
    return lfft, np.fft.rfftfreq(paso, d=1 / fs)


def _banda(lfft, f, banda):
    """Potencia de una banda en cada segundo y canal: media de sus columnas de frecuencia, (canales, segundos)."""
    desde, hasta = banda
    return np.nanmean(lfft[..., (f >= desde - 1e-9) & (f < hasta - 1e-9)], axis=-1)


def medidas_altas(clip, fs=FS_OBJETIVO):
    """Las 96 medidas de un clip ancho y su espectro medio.

    Parámetros:
        clip: (16, muestras) a 256 Hz, en µV (leer_clip_ancho()). Necesita al menos 1 s completo.
    Devuelve:
        (medidas, espectro): float32 (96,) en el orden de nombres_medidas_altas() y float32 (110,) con el log10 medio
        de cada frecuencia de 1 a 110 Hz. Todo NaN si el clip no tiene ni un segundo completo.
    """
    n = len(nombres_medidas_altas())
    f_espectro = frecuencias_espectro(fs)
    if clip.shape[1] < int(fs):
        return np.full(n, np.nan, np.float32), np.full(len(f_espectro), np.nan, np.float32)
    lfft, f = log_fft_segundos(clip, fs)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', category=RuntimeWarning)
        referencia = np.nanmean(_banda(lfft, f, BANDA_REFERENCIA_HZ), axis=1)                 # (canales,)
        por_medida = {m: [] for m in MEDIDAS_ALTAS}
        for banda in BANDAS_ALTAS_HZ.values():
            potencia = _banda(lfft, f, banda)                                                    # (canales, segundos)
            nivel = np.nanmean(potencia, axis=1)
            por_medida['nivel'].append(nivel)
            por_medida['variacion'].append(np.nanstd(potencia, axis=1))
            por_medida['cociente'].append(nivel - referencia)
        espectro = np.nanmean(lfft, axis=(0, 1))[np.isin(f, f_espectro)]
    medidas = np.concatenate([np.concatenate(por_medida[m]) for m in MEDIDAS_ALTAS])
    return medidas.astype(np.float32), espectro.astype(np.float32)
