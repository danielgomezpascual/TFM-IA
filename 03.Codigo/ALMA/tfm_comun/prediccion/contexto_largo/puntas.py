"""
Contar puntas: "chispazos" cortos y picudos del EEG que pueden salir entre crisis.

Motivo para cambiar: que cambie qué se cuenta como punta.

En sencillo: se quita lo lento de la señal (menos de 10 Hz) y se buscan picos que sobresalgan mucho de lo normal de ese
canal en ese minuto. Es un contador SENCILLO: también cuenta parpadeos, músculo y electrodos sueltos. Sirve para comparar a
un niño consigo mismo, no como diagnóstico, y ningún neurofisiólogo lo ha revisado.
"""

import numpy as np
from scipy.signal import butter, find_peaks, sosfilt

from tfm_comun.prediccion.contexto_largo import parametros as P


def contar_puntas(minutos, fs):
    """Puntas de cada minuto y canal. minutos: (n, canales, muestras) en µV ya filtrados. Devuelve int16 (n, canales)."""
    sos = butter(2, 10, btype='highpass', fs=fs, output='sos')
    rapida = np.abs(sosfilt(sos, minutos, axis=-1))
    rapida[..., :int(fs)] = 0                                          # el primer segundo es el arranque del filtro
    normal = np.median(rapida, axis=-1) / 0.6745                       # desviación típica "a prueba de picos"
    liston = np.maximum(P.PUNTA_VECES * normal, P.PUNTA_MIN_UV)
    cuenta = np.zeros(minutos.shape[:2], dtype=np.int16)
    for i, c in zip(*np.nonzero(rapida.max(axis=-1) >= liston)):
        cuenta[i, c] = len(find_peaks(rapida[i, c], height=liston[i, c], distance=int(P.PUNTA_SEPARACION_S * fs))[0])
    return cuenta
