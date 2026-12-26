"""
Contar puntas como las busca un neurólogo: cortas, picudas, sueltas y en electrodos vecinos.

Motivo para cambiar: que cambie qué se cuenta como punta.

Una punta es un "chispazo" de 20-70 ms que sobresale del fondo. Para no confundirla con otras cosas se le piden siete:
    1. sobresale : al menos VECES veces lo normal de ese canal en ese minuto, y MIN_UV µV
    2. es corta  : si es ancha es una onda lenta o un parpadeo
    3. va suelta : si a su alrededor hay muchas parecidas es músculo o un ritmo (alfa, husos), no una punta
    4. tiene vecinos : se ve a la vez en dos canales que comparten electrodo. En uno solo suele ser un electrodo malo;
                       en casi todos a la vez, un movimiento
    5. no es un salto de electrodo : enorme y solo en los canales de UN electrodo
    6. no hay músculo alrededor : si justo entonces todo el EEG se llena de ruido rápido, es un gesto
    7. no es un parpadeo : los parpadeos salen a la vez en los canales de la frente de los dos lados, y en ninguno más
Es un contador automático fijado a mano: NO lo ha validado ningún neurofisiólogo. Sirve para comparar a un niño consigo mismo.
Cada minuto se analiza cuando ya ha acabado, así que puede mirar a los dos lados de la punta sin ver el futuro.
"""

import numpy as np
from scipy.signal import butter, find_peaks, sosfiltfilt

from tfm_comun.dataset.canales import CANALES_BIPOLARES_COMUNES
from tfm_comun.prediccion.neurologo import parametros as P

CANALES = [c.split('-') for c in CANALES_BIPOLARES_COMUNES]
VECINOS = np.array([[i != j and bool(set(a) & set(b)) for j, b in enumerate(CANALES)] for i, a in enumerate(CANALES)])
FRENTE_IZQ = {i for i, c in enumerate(CANALES) if 'FP1' in c}
FRENTE_DER = {i for i, c in enumerate(CANALES) if 'FP2' in c}


def _candidatas(senal, rapida, fs):
    """Picos de un canal que sobresalen, son cortos y van sueltos: (muestra, altura) de cada uno."""
    fuerza = np.abs(rapida)
    minuto = int(60 * fs)
    n = int(np.ceil(len(fuerza) / minuto))
    normal = np.array([np.median(fuerza[i * minuto:(i + 1) * minuto]) for i in range(n)]) / 0.6745
    liston = np.maximum(P.VECES * np.repeat(normal, minuto)[:len(fuerza)], P.MIN_UV_RAPIDA)
    picos, datos = find_peaks(fuerza, height=liston, width=(None, P.MAX_ANCHO_S * fs), rel_height=0.5)
    if not len(picos):
        return picos, np.empty(0)
    todos, alturas = find_peaks(fuerza, height=liston.min() * P.PARECIDA)
    alturas = alturas['peak_heights']
    margen, propio, cuarto = int(P.SUELTA_S * fs), int(P.MISMA_PUNTA_S * fs), int(0.1 * fs)
    bien = np.zeros(len(picos), dtype=bool)
    for k, (p, h) in enumerate(zip(picos, datos['peak_heights'])):
        a, b = np.searchsorted(todos, [p - margen, p + margen])
        lejos = np.abs(todos[a:b] - p) > propio
        parecidas = int((lejos & (alturas[a:b] >= P.PARECIDA * h)).sum())
        trozo = senal[max(p - cuarto, 0):p + cuarto]
        bien[k] = parecidas <= P.MAX_PARECIDAS and np.ptp(trozo) >= P.MIN_UV
    return picos[bien], datos['peak_heights'][bien]


def _musculo(senal, fs):
    """True en las muestras con mucho más ruido rápido (> 28 Hz, media de los canales) que lo normal de su minuto."""
    ruido = np.abs(sosfiltfilt(butter(2, P.MUSCULO_HZ, btype='highpass', fs=fs, output='sos'), senal, axis=-1)).mean(axis=0)
    ventana = int(0.3 * fs)
    ruido = np.convolve(ruido, np.ones(ventana) / ventana, mode='same')
    minuto = int(60 * fs)
    normal = np.concatenate([np.full(len(m), np.median(m)) for m in np.split(ruido, range(minuto, len(ruido), minuto))])
    return ruido > P.MUSCULO_VECES * normal


def buscar_puntas(senal, fs):
    """Las puntas de un trozo seguido de señal (16 canales × muestras, µV, ya filtrada a 0,5-40 Hz).

    Devuelve una lista de (muestra, canales): dónde está la punta más alta y en qué canales se ve.
    """
    rapida = sosfiltfilt(butter(2, P.BANDA_HZ, btype='bandpass', fs=fs, output='sos'), senal, axis=-1)
    muestras, canales, alturas = [], [], []
    for c in range(len(senal)):
        m, h = _candidatas(senal[c], rapida[c], fs)
        muestras.append(m), alturas.append(h), canales.append(np.full(len(m), c))
    muestras, canales, alturas = np.concatenate(muestras), np.concatenate(canales), np.concatenate(alturas)
    orden = np.argsort(muestras)
    muestras, canales, alturas = muestras[orden], canales[orden], alturas[orden]
    grupos = np.split(np.arange(len(muestras)), np.flatnonzero(np.diff(muestras) > P.A_LA_VEZ_S * fs) + 1) if len(muestras) else []
    puntas, musculo = [], _musculo(senal, fs)
    for g in grupos:
        vistos = sorted(set(canales[g].tolist()))
        if not 2 <= len(vistos) <= P.MAX_CANALES or not VECINOS[np.ix_(vistos, vistos)].any():
            continue
        parpadeo = set(vistos) <= FRENTE_IZQ | FRENTE_DER and FRENTE_IZQ & set(vistos) and FRENTE_DER & set(vistos)
        m = int(muestras[g][np.argmax(alturas[g])])
        un_electrodo = bool(set.intersection(*(set(CANALES[c]) for c in vistos)))
        salto = un_electrodo and np.ptp(senal[vistos, max(m - int(0.1 * fs), 0):m + int(0.1 * fs)], axis=1).max() > P.SALTO_UV
        if not parpadeo and not salto and not musculo[m] and m >= fs:                     # el primer segundo del fichero no vale
            puntas.append((m, vistos))
    return puntas


def puntas_por_minuto(puntas, n_minutos, fs):
    """int16 (minutos, 17): en cuántas puntas participa cada canal y, en la última columna, cuántas puntas hay."""
    cuenta = np.zeros((n_minutos, len(CANALES) + 1), dtype=np.int16)
    for muestra, vistos in puntas:
        m = int(muestra // (60 * fs))
        if m < n_minutos:
            cuenta[m, vistos] += 1
            cuenta[m, -1] += 1
    return cuenta
