"""Lo que se guarda de cada clip: la log-FFT de cada segundo, SIN normalizar.

Motivo para cambiar: que cambie cómo se calcula la entrada de la red.

Imagen: fase_02_preparacion/img/clip_paso_a_paso.png (del clip a la matriz)

Qué se hace, en sencillo (como Tang et al., 2022):
    1. El clip se parte en trozos de 1 s (12 o 60 pasos).
    2. De cada segundo y canal, la FFT dice CUÁNTO hay de cada ritmo (1, 2, ..., 40 Hz): 40 números.
    3. Se pasa a logaritmo (log10): así 10 µV y 1.000 µV quedan a 2 puntos de distancia, no a 990.
    4. Los segundos de relleno (clips cortos) y los canales sin señal quedan VACÍOS (NaN): así se distinguen de
       una señal real y la normalización no los cuenta.

Por qué NO se normaliza aquí (cambio del 2026-11-27): normalizar es una cuenta rapidísima y hay varias formas
(adaptador/normalizacion.py). En la primera ejecución, normalizar por clip y canal dejó el espectro de ⚡ y de 💤
casi igual (F02.05, §9.3): se perdía el volumen, que en una crisis sube de verdad. Guardando sin normalizar, la
Fase 3 compara las formas con datos y elige, sin repetir este paso.
"""

import numpy as np

from tfm_comun.adaptador.parametros import (AMPLITUD_MINIMA, ENERGIA_MINIMA, FRECUENCIA_MAX_HZ, FRECUENCIA_MIN_HZ,
                                            PASO_S)


def frecuencias(fs, paso_s=PASO_S, minima=FRECUENCIA_MIN_HZ, maxima=FRECUENCIA_MAX_HZ):
    """Las frecuencias (Hz) que ve la red: [1, 2, ..., 40] con pasos de 1 s."""
    todas = np.fft.rfftfreq(int(round(paso_s * fs)), d=1 / fs)
    return todas[(todas >= minima - 1e-9) & (todas <= maxima + 1e-9)]


def pasos_reales(segundos_validos, paso_s=PASO_S):
    """Cuántos pasos COMPLETOS de señal real tiene cada clip (el resto es relleno)."""
    return np.floor(np.asarray(segundos_validos, dtype=float) / paso_s + 1e-9).astype(int)


def log_fft_clips(clips, fs, segundos_validos, paso_s=PASO_S):
    """Log10 de la amplitud de la FFT de cada segundo de cada canal de cada clip, sin normalizar.

    Parámetros:
        clips: array (clips, canales, muestras) en µV (de cortes.cortar()).
        fs: Hz (256). segundos_validos: segundos de señal real de cada clip (el resto es relleno).

    Devuelve:
        Array float16 (clips, pasos, canales, frecuencias): (n, 12, 16, 40) en 🏥 TUSZ y (n, 60, 16, 40) en 🧒 CHB-MIT,
        en el orden de Tang (la red lee el clip paso a paso; en cada paso, 16 canales con sus 40 frecuencias).
        NaN en los pasos de relleno y en los canales sin señal. Para la red: normalizacion.normalizar().
    """
    clips = np.asarray(clips, dtype=np.float32)
    n, canales, muestras = clips.shape
    paso = int(round(paso_s * fs))
    pasos = muestras // paso
    trozos = clips[..., :pasos * paso].reshape(n, canales, pasos, paso)
    amplitud = np.abs(np.fft.rfft(trozos, axis=-1))
    todas = np.fft.rfftfreq(paso, d=1 / fs)
    elegidas = (todas >= FRECUENCIA_MIN_HZ - 1e-9) & (todas <= FRECUENCIA_MAX_HZ + 1e-9)
    salida = np.log10(np.maximum(amplitud[..., elegidas], AMPLITUD_MINIMA))          # (clips, canales, pasos, frec)

    # Vacío (NaN) en los pasos de relleno y en los canales sin señal
    valido = np.arange(pasos)[None, :] < pasos_reales(segundos_validos, paso_s)[:, None]        # (clips, pasos)
    energia = (trozos.astype(np.float64) ** 2).sum(axis=-1)                                     # (clips, canales, pasos)
    con_senal = np.where(valido[:, None, :], energia, 0).sum(axis=-1) > ENERGIA_MINIMA          # (clips, canales)
    salida = np.where(valido[:, None, :, None] & con_senal[:, :, None, None], salida, np.nan)
    return np.transpose(salida, (0, 2, 1, 3)).astype(np.float16)


def picos_uv(clips, fs, segundos_validos):
    """El valor más alto (en valor absoluto, µV) de cada clip, solo en su parte con señal real. Sirve para marcar
    artefactos (muy alto) y señal plana (muy bajo)."""
    clips = np.asarray(clips, dtype=np.float32)
    largo = np.round(np.asarray(segundos_validos, dtype=float) * fs).astype(int)
    mascara = np.arange(clips.shape[-1])[None, :] < largo[:, None]
    return np.where(mascara[:, None, :], np.abs(clips), 0).max(axis=(1, 2))


def valor_en(lfft, fs, frecuencia_hz):
    """Media, en cada clip, de una log-FFT en la frecuencia más cercana a frecuencia_hz (en sus pasos y canales con
    señal). Sirve para medir una aguja antes y después de quitarla (F02.05, §9.2)."""
    f = frecuencias(fs)
    columna = int(np.argmin(np.abs(f - frecuencia_hz)))
    with np.errstate(all='ignore'):
        return np.nanmean(np.asarray(lfft[..., columna], dtype=np.float32), axis=(1, 2))
