"""
De un clip de señal a sus medidas: nivel y variación de cada banda en cada canal (como la línea base).

Motivo para cambiar: que cambie qué se mide de cada clip.

Es la misma cuenta que hacen hoy el adaptador (adaptador/log_fft.py) y la línea base (linea_base/medidas_clip.py),
pero con todas las frecuencias (hasta 128 Hz) y con los canales que se pidan:
    1. El clip se parte en segundos; de cada segundo y canal, la FFT dice cuánto hay de cada ritmo (1, 2, ... Hz), en log10.
       Los segundos de relleno (clips cortos) y los canales sin señal quedan vacíos (NaN), como en el adaptador.
    2. En cada segundo, la potencia de cada banda = la media de sus frecuencias.
    3. A lo largo del clip: 'nivel' (la media) y 'variacion' (la desviación típica) de cada banda y canal.
Con la receta A salen exactamente las 160 medidas de la línea base (5 bandas × 16 canales × 2).
"""

import warnings

import numpy as np

from tfm_comun.adaptador.parametros import AMPLITUD_MINIMA, ENERGIA_MINIMA
from tfm_comun.pruebas_entrada.parametros import BANDAS_MEDIDAS_HZ, MEDIDAS


def log_fft_segundos(clips, fs, segundos_validos):
    """Log10 de la amplitud de la FFT de cada segundo: float32 (clips, canales, segundos, frecuencias) y las frecuencias.

    Parámetros:
        clips: (clips, canales, muestras) en µV, con ceros de relleno al final de los clips cortos.
        fs: Hz (256). segundos_validos: segundos de señal real de cada clip.
    """
    clips = np.asarray(clips, dtype=np.float32)
    n, canales, muestras = clips.shape
    paso = int(round(fs))
    pasos = muestras // paso
    trozos = clips[..., :pasos * paso].reshape(n, canales, pasos, paso)
    salida = np.log10(np.maximum(np.abs(np.fft.rfft(trozos, axis=-1)), AMPLITUD_MINIMA)).astype(np.float32)
    # Vacío (NaN) en los segundos de relleno y en los canales sin señal (como adaptador/log_fft.py)
    reales = np.floor(np.asarray(segundos_validos, dtype=float) + 1e-9).astype(int)
    valido = np.arange(pasos)[None, :] < reales[:, None]                                         # (clips, pasos)
    energia = (trozos.astype(np.float64) ** 2).sum(axis=-1)                                      # (clips, canales, pasos)
    con_senal = np.where(valido[:, None, :], energia, 0).sum(axis=-1) > ENERGIA_MINIMA            # (clips, canales)
    salida = np.where(valido[:, None, :, None] & con_senal[:, :, None, None], salida, np.nan)
    return salida, np.fft.rfftfreq(paso, d=1 / fs)


def nombres_medidas(canales, bandas):
    """['nivel_delta_FP1-F7', ...]: el nombre de cada medida, en el orden de medidas_de_lfft() (medida, banda, canal)."""
    return [f'{m}_{b}_{c}' for m in MEDIDAS for b in bandas for c in canales]


def medidas_de_lfft(lfft, frecuencias, bandas, filas_canales):
    """Las medidas de unos clips con unas bandas y unos canales: float32 (clips, 2 × bandas × canales).

    Parámetros:
        lfft, frecuencias: de log_fft_segundos(). bandas: lista de nombres de BANDAS_MEDIDAS_HZ.
        filas_canales: qué canales (filas de la lectura) usa la receta.
    """
    x = lfft[:, filas_canales]                                                       # (clips, canales, pasos, frec)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', category=RuntimeWarning)
        por_banda = []
        for b in bandas:
            a, z = BANDAS_MEDIDAS_HZ[b]
            columnas = np.flatnonzero((frecuencias >= a - 1e-9) & (frecuencias < z - 1e-9))
            por_banda.append(np.nanmean(x[..., columnas], axis=-1))                  # (clips, canales, pasos)
        por_banda = np.stack(por_banda, axis=1)                                      # (clips, bandas, canales, pasos)
        nivel = np.nanmean(por_banda, axis=-1)
        variacion = np.nanstd(por_banda, axis=-1)
    n = len(x)
    return np.concatenate([nivel.reshape(n, -1), variacion.reshape(n, -1)], axis=1).astype(np.float32)
