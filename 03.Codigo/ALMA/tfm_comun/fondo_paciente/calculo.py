"""La log-FFT de un fichero entero y su fondo causal: la mediana de los minutos ANTERIORES, sin mirar el futuro.

Motivo para cambiar: que cambie cómo se resume "lo normal" (mediana, ventana, resolución).

En sencillo: para cada momento t del fichero se mira lo que pasó en los 10 min anteriores (de t − 10 min a t, nunca
después) y se apunta la mediana de cada canal y frecuencia. Es la mediana, no la media: si en esos minutos hubo una
crisis corta, apenas la mueve (como la nota mediana de una clase no cambia porque un alumno saque un 0).

    t = 0 ... 60 s       -> poca historia: sin fondo propio (NaN); al usarlo, se pone el fondo global
    t = 60 s ... 10 min  -> la mediana de lo que haya desde el segundo 10
    t > 10 min           -> la mediana de los 10 min anteriores

El fondo de la fila j vale para los clips que empiezan entre j·paso y (j+1)·paso: su historia acaba ANTES del clip.
"""

import warnings

import numpy as np

from tfm_comun.adaptador.log_fft import log_fft_clips


def lfft_segundos(senal, fs, trozo_s=600):
    """Log-FFT de cada segundo de una señal entera: array float16 (segundos, canales, 40), NaN en canales sin señal.

    Es la misma cuenta que el adaptador (adaptador/log_fft.py), hecha a trozos de 10 min para no llenar la memoria.
    """
    fs = int(round(fs))
    n = senal.shape[1] // fs
    partes = []
    for a in range(0, n, trozo_s):
        b = min(n, a + trozo_s)
        partes.append(log_fft_clips(senal[None, :, a * fs:b * fs], fs, [b - a])[0])
    return np.concatenate(partes) if partes else np.empty((0, senal.shape[0], 40), dtype=np.float16)


def fondo_causal(lfft, ventana_s, paso_s, min_historia_s, descarte_inicio_s=0, submuestreo_s=1):
    """El fondo de cada paso: (fondos, historia).

    Parámetros:
        lfft: (segundos, canales, frecuencias) de lfft_segundos().
        ventana_s: segundos hacia atrás (600). paso_s: cada cuántos segundos (10). min_historia_s: por debajo, NaN.
        descarte_inicio_s: segundos del principio que no cuentan. submuestreo_s: 1 de cada tantos segundos.
    Devuelve:
        fondos: float16 (pasos, canales, frecuencias), NaN donde no hay historia suficiente.
        historia: segundos de historia usados en cada paso (int).
    """
    x = np.asarray(lfft, dtype=np.float32)
    n = len(x)
    pasos = int(np.ceil(n / paso_s)) if n else 0
    fondos = np.full((pasos, *x.shape[1:]), np.nan, dtype=np.float32)
    historia = np.zeros(pasos, dtype=int)
    inicio_valido = int(np.ceil(descarte_inicio_s))
    for j in range(pasos):
        t = j * paso_s
        a = max(inicio_valido, t - ventana_s)
        historia[j] = max(0, t - a)
        if historia[j] < min_historia_s:
            continue
        ventana = x[a:t:submuestreo_s]
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', category=RuntimeWarning)          # canales sin señal: todo NaN
            fondos[j] = np.nanmedian(ventana, axis=0)
    return fondos.astype(np.float16), historia


def mediana_fichero(lfft):
    """La mediana de todo un fichero (canales, frecuencias): para el fondo global (solo con ficheros de 🔵 train)."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', category=RuntimeWarning)
        return np.nanmedian(np.asarray(lfft, dtype=np.float32), axis=0)
