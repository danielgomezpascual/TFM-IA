"""
La punta-onda de cada ausencia: cuánto voltaje tiene, a qué frecuencia va y cuánto sube sobre el fondo del paciente.

Motivo para cambiar: que cambie cómo se mide una ausencia o su fondo.

En sencillo: una ausencia es un ritmo de ~3 Hz que aparece de golpe en toda la cabeza. Aquí se mide con la señal
limpia de F02.02.TUSZ (µV, 256 Hz), en los canales frontocentrales:
    - amplitud: cuánto se mueve la señal (desviación típica, en µV);
    - frecuencia: dónde está el pico del espectro entre 2 y 4,5 Hz;
    - subida: cuántas veces más potencia hay a 2-4 Hz en la ausencia que en el fondo del MISMO paciente.
La subida es "comparar a cada uno consigo mismo": no depende del volumen del equipo.
"""

import numpy as np
from scipy.signal import welch

FS = 256


def indices(canales, elegidos):
    """Posición de cada canal elegido dentro de la lista de canales de la señal."""
    return [list(canales).index(c) for c in elegidos]


def espectro(senal, segundos_ventana, fs=FS):
    """Espectro medio de los canales (Welch): (frecuencias, potencia). senal: (canales, muestras) en µV."""
    x = np.asarray(senal, dtype=np.float32)
    nperseg = int(min(segundos_ventana * fs, x.shape[1]))
    f, p = welch(x, fs=fs, nperseg=nperseg, axis=-1)
    return f, np.nanmean(p, axis=0)


def medir(senal, banda_hz, segundos_ventana, fs=FS):
    """{'amplitud_uv', 'pico_hz', 'potencia_banda'} de un trozo de señal (canales, muestras) en µV."""
    x = np.asarray(senal, dtype=np.float32)
    f, p = espectro(x, segundos_ventana, fs)
    en_banda = (f >= banda_hz[0]) & (f <= banda_hz[1])
    return {'amplitud_uv': float(np.nanmedian(np.nanstd(x, axis=1))),
            'pico_hz': float(f[en_banda][np.argmax(p[en_banda])]) if en_banda.any() else np.nan,
            'potencia_banda': float(np.nanmean(p[(f >= 2) & (f <= 4)]))}


def fondo(trozos, banda_hz, segundos_ventana, minutos, fs=FS):
    """Medidas del fondo de un paciente con sus primeros `minutos` de 💤 (lista de señales (canales, muestras))."""
    quedan = int(minutos * 60 * fs)
    partes = []
    for t in trozos:
        if quedan <= 0:
            break
        partes.append(np.asarray(t[:, :quedan], dtype=np.float32))
        quedan -= partes[-1].shape[1]
    if not partes:
        return {'amplitud_uv': np.nan, 'pico_hz': np.nan, 'potencia_banda': np.nan, 'minutos': 0.0}
    junto = np.concatenate(partes, axis=1)
    return {**medir(junto, banda_hz, segundos_ventana, fs), 'minutos': junto.shape[1] / fs / 60}
