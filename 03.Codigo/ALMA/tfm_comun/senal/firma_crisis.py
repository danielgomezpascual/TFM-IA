"""
Medidas para describir una crisis frente al resto de la señal: amplitud, espectro y frecuencia característica.

Motivo para cambiar: que cambie cómo se mide la "firma" de una crisis (amplitud, espectro, bandas).
Sirven para los dos corpus: reciben la señal ya filtrada y en µV (matriz canales x muestras) y no saben
de qué corpus viene. Las usan F01.03v (🏥 TUSZ) y F01.03v.CHB (🧒 CHB-MIT).
Las bandas (delta, theta...) están en bandas.py; el espectro "general" del visor, en espectro.py.

Todas las funciones reciben lo que necesitan como parámetros (no usan variables del notebook), así que se
pueden probar y reutilizar solas.
"""

import numpy as np
import pandas as pd
from scipy import signal

from tfm_comun.senal.bandas import BANDAS_HZ

SEGMENTO_WELCH_S = 2   # trozos de 2 s para el espectro de Welch: resolución de 0,5 Hz


def rms_por_segundo(senal_uv, fs):
    """Amplitud (RMS) de cada segundo de la señal, media de todos los canales.

    Qué hace:
        1. Corta la señal en trozos de 1 s (se descarta el último trozo si está incompleto).
        2. RMS de cada trozo y canal: raíz de la media de los cuadrados (la "amplitud típica" del trozo).
        3. Media de los canales: un valor por segundo.

    Parámetros:
        senal_uv: matriz (canales x muestras) en µV.
        fs: frecuencia de muestreo (Hz).

    Devuelve:
        (t_rms, rms): segundo central de cada trozo (0,5; 1,5...) desde el inicio de la señal, y su RMS en µV.
    """
    muestras_1s = int(fs)
    n_seg = senal_uv.shape[1] // muestras_1s
    trozos = senal_uv[:, :n_seg * muestras_1s].reshape(senal_uv.shape[0], n_seg, muestras_1s)
    rms = np.sqrt((trozos ** 2).mean(axis=2)).mean(axis=0)
    return np.arange(n_seg) + 0.5, rms


def espectro_tramo(senal_uv, tiempos, fs, t_ini, t_fin):
    """Espectro de Welch (µV²/Hz) de un tramo de la señal, medio de todos los canales.

    Parámetros:
        senal_uv: matriz (canales x muestras) en µV.
        tiempos: tiempo de cada muestra (s), en la misma escala que t_ini y t_fin.
        fs: frecuencia de muestreo (Hz).
        t_ini, t_fin: tramo a medir (s).

    Devuelve:
        (frecuencias, potencia): frecuencias en Hz y potencia media de los canales en µV²/Hz.
    """
    tramo = (tiempos >= t_ini) & (tiempos < t_fin)
    frecuencias, potencia = signal.welch(senal_uv[:, tramo], fs=fs, nperseg=int(SEGMENTO_WELCH_S * fs))
    return frecuencias, potencia.mean(axis=0)


def fondo_1f(frecuencias, potencia, rango=(1, 30)):
    """Recta del fondo 1/f: la potencia que tendría el EEG en cada frecuencia si no hubiera ningún ritmo.

    El EEG tiene más potencia cuanto más lenta es la frecuencia; en escala log-log esa caída es casi una recta.
    Se ajusta una recta a log10(potencia) frente a log10(frecuencia) dentro del rango.

    Devuelve:
        Una función: fondo(f) = potencia del fondo a la frecuencia f (µV²/Hz).
    """
    banda = (frecuencias >= rango[0]) & (frecuencias <= rango[1])
    pendiente, corte = np.polyfit(np.log10(frecuencias[banda]), np.log10(potencia[banda]), 1)
    return lambda f: 10 ** (corte + pendiente * np.log10(f))


def frecuencia_caracteristica(frecuencias, potencia, rango=(1, 30)):
    """Frecuencia del pico que más sobresale del fondo 1/f (mayor cociente potencia / fondo), en Hz.

    No se usa el máximo del espectro tal cual: por la caída 1/f saldría casi siempre la frecuencia más baja.
    """
    banda = (frecuencias >= rango[0]) & (frecuencias <= rango[1])
    sobre_fondo = potencia[banda] / fondo_1f(frecuencias, potencia, rango)(frecuencias[banda])
    return frecuencias[banda][sobre_fondo.argmax()]


def potencia_por_canal(senal_uv, tiempos, fs, canales, t_ini, t_fin, frecuencia):
    """Potencia de Welch de cada canal a una frecuencia (µV²/Hz) en un tramo.

    Sirve para ver si un cambio está en todos los canales o solo en algunos (p. ej. un electrodo con artefacto).

    Devuelve:
        Serie {canal: potencia}.
    """
    tramo = (tiempos >= t_ini) & (tiempos < t_fin)
    f, potencia = signal.welch(senal_uv[:, tramo], fs=fs, nperseg=int(SEGMENTO_WELCH_S * fs))
    return pd.Series(potencia[:, np.argmin(np.abs(f - frecuencia))], index=canales)


def potencia_relativa_por_ventana(senal_uv, fs, ventana_s=2):
    """Reparto de la potencia entre las bandas (en %) en cada ventana de la señal, media de los canales.

    Qué hace:
        1. Corta la señal en ventanas de ventana_s segundos (sin solape).
        2. Espectro de Welch de cada ventana y canal.
        3. Potencia de cada banda (BANDAS_HZ): suma de sus frecuencias; media de los canales.
        4. Potencia relativa: cada banda dividida por la suma de todas, en %.
        Las ventanas con algún valor NaN (huecos sin grabar) salen con NaN.

    Parámetros:
        senal_uv: matriz (canales x muestras) en µV, sin cortar por arriba si se quiere ver gamma.
        fs: frecuencia de muestreo (Hz).
        ventana_s: duración de cada ventana (s).

    Devuelve:
        DataFrame con una columna por banda y una fila por ventana; el índice es el centro de cada ventana
        en segundos desde el inicio de la señal.
    """
    muestras_v = int(ventana_s * fs)
    n_v = senal_uv.shape[1] // muestras_v
    ventanas = senal_uv[:, :n_v * muestras_v].reshape(senal_uv.shape[0], n_v, muestras_v)
    frecuencias, psd = signal.welch(ventanas, fs=fs, nperseg=muestras_v, axis=-1)
    potencia = pd.DataFrame({b: psd[..., (frecuencias >= lo) & (frecuencias < hi)].sum(axis=-1).mean(axis=0)
                             for b, (lo, hi) in BANDAS_HZ.items()})
    relativa = potencia.div(potencia.sum(axis=1), axis=0) * 100
    relativa.index = (np.arange(n_v) + 0.5) * ventana_s
    return relativa
