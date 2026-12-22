"""
Picos estrechos en el espectro: interferencias de frecuencia fija (un "pitido" que no viene del cerebro).

Motivo para cambiar: que cambie cómo se detecta una interferencia en el espectro.

En sencillo:
    El espectro del EEG es una "cuesta abajo" suave: mucha potencia en las frecuencias lentas y cada vez
    menos en las rápidas. El cerebro casi nunca hace un pico muy fino. Si en una frecuencia exacta
    (p. ej. 16 Hz) sale una aguja que sobresale de la cuesta, casi seguro es una máquina cercana (una bomba,
    un monitor, el propio equipo), como el zumbido de 60 Hz de la red eléctrica, pero en otra frecuencia.
    En CHB-MIT se vieron agujas así en chb01 (16, 28, 32 y 36 Hz; F01.03v.CHB).

Cómo se detecta (tres pasos):
    1. FONDO: se calcula la cuesta suave quitando las agujas con un filtro de mediana de ANCHO_FONDO_HZ.
       La mediana de una ventana ignora un valor raro: así la aguja no "levanta" el fondo.
    2. EXCESO: cuántos dB sobresale el espectro de ese fondo en cada frecuencia (0 dB = nada).
       Recordatorio de dB: +3 dB = el doble de potencia, +6 dB = 4 veces, +10 dB = 10 veces.
    3. PICO ESTRECHO: un máximo del exceso que pasa de UMBRAL_PICO_DB y mide menos de ANCHO_MAXIMO_HZ de ancho.
       Lo de "estrecho" separa las máquinas (agujas finas) del ritmo alfa del cerebro (una joroba de 2-3 Hz).

Peine de armónicos: si varias agujas caen en múltiplos de una misma frecuencia (4, 8, 12, 16... Hz), es la
"huella" de una máquina (el cerebro no hace eso). Lo detecta base_del_peine().

Por qué importa en la predicción: si una aguja sale solo en el ⏳ preictal o solo en el 💤 interictal de un
paciente, un modelo podría aprender "si hay pitido, es preictal" en vez de la crisis. Es un atajo.

Imagen: fase_02_preparacion/chbmit/img/pico_estrecho.png
"""

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import find_peaks, welch

SEGMENTO_ESPECTRO_S = 4   # trozos de Welch de 4 s: resolución de 0,25 Hz (fina, para ver agujas estrechas)
ANCHO_FONDO_HZ = 3        # ventana de la mediana que dibuja el fondo: más ancha que una aguja, más estrecha que la cuesta
UMBRAL_PICO_DB = 6        # una aguja tiene que sobresalir al menos 6 dB (4 veces la potencia del fondo)
ANCHO_MAXIMO_HZ = 1       # ...y medir menos de 1 Hz de ancho (a media altura): si es más ancha, es un ritmo del cerebro
RANGO_PICOS_HZ = (2, 40)  # dónde se buscan: dentro del paso banda (por debajo de 2 Hz la cuesta es muy empinada)


def espectro_medio(senal, fs):
    """Espectro (Welch) de una señal, medio de todos sus canales.

    Parámetros:
        senal: matriz (canales x muestras), en µV. fs: frecuencia de muestreo (Hz).

    Devuelve:
        (frecuencias, potencia): dos arrays; potencia en µV²/Hz, media de los canales.
    """
    frecuencias, potencia = welch(np.asarray(senal, dtype=np.float64), fs=fs, nperseg=int(SEGMENTO_ESPECTRO_S * fs),
                                  axis=-1)
    return frecuencias, potencia.mean(axis=0)


def exceso_sobre_fondo(frecuencias, potencia):
    """Cuántos dB sobresale el espectro de su fondo suave en cada frecuencia (pasos 1 y 2).

    Qué hace:
        Pasa la potencia a dB (10·log10), dibuja el fondo con un filtro de mediana de ANCHO_FONDO_HZ y resta.

    Devuelve:
        (exceso_db, fondo_db): dos arrays del tamaño de frecuencias. exceso_db = 0 donde no hay nada raro.
    """
    paso_hz = frecuencias[1] - frecuencias[0]
    ancho = int(round(ANCHO_FONDO_HZ / paso_hz)) | 1          # nº de puntos de la ventana (impar)
    potencia_db = 10 * np.log10(np.asarray(potencia) + 1e-12)
    fondo_db = median_filter(potencia_db, size=ancho, mode='nearest')
    return potencia_db - fondo_db, fondo_db


def picos_estrechos(frecuencias, exceso_db):
    """Las agujas del espectro: picos del exceso altos (≥ UMBRAL_PICO_DB) y estrechos (< ANCHO_MAXIMO_HZ) (paso 3).

    Devuelve:
        Lista de (frecuencia_hz, exceso_db) de cada aguja dentro de RANGO_PICOS_HZ, de más alta a más baja.
    """
    paso_hz = frecuencias[1] - frecuencias[0]
    indices, propiedades = find_peaks(exceso_db, height=UMBRAL_PICO_DB, width=(None, ANCHO_MAXIMO_HZ / paso_hz),
                                      rel_height=0.5)
    picos = [(float(frecuencias[i]), float(exceso_db[i])) for i in indices
             if RANGO_PICOS_HZ[0] <= frecuencias[i] <= RANGO_PICOS_HZ[1]]
    return sorted(picos, key=lambda par: -par[1])


def base_del_peine(frecuencias_agujas, tolerancia_hz=0.25, minimo=4):
    """¿Caen las agujas en múltiplos de una misma frecuencia (un "peine")? Si es así, devuelve esa frecuencia base.

    En sencillo: agujas a 12, 16, 20, 24 y 28 Hz son todas múltiplos de 4 Hz: es una sola máquina que "pita"
    a 4 Hz y a sus múltiplos (armónicos). El cerebro no hace eso.

    Qué hace:
        Prueba bases posibles (cada aguja dividida entre 1, 2, 3, 4 y 5, de 2 Hz en adelante), de la más alta
        a la más baja, y se queda con la primera que explica al menos `minimo` agujas distintas y el 80 % de ellas.
        Se pide un mínimo de 4 porque con 2 o 3 agujas casi siempre se encuentra alguna base por casualidad.

    Parámetros:
        frecuencias_agujas: frecuencias (Hz) de las agujas de un paciente.
        tolerancia_hz: cuánto puede separarse una aguja del múltiplo exacto (por la resolución de 0,25 Hz).

    Devuelve:
        La frecuencia base del peine (Hz) o None si no hay peine.
    """
    agujas = sorted({round(float(f) * 4) / 4 for f in frecuencias_agujas})   # sin repetir (misma aguja en las dos clases)
    if len(agujas) < minimo:
        return None
    bases = sorted({round(f / k * 4) / 4 for f in agujas for k in range(1, 6) if f / k >= 2}, reverse=True)
    for base in bases:
        en_el_peine = [f for f in agujas if abs(f - base * round(f / base)) <= tolerancia_hz]
        if len(en_el_peine) >= minimo and len(en_el_peine) >= 0.8 * len(agujas):
            return base
    return None


def exceso_en(frecuencias, exceso_db, objetivo_hz, tolerancia_hz=0.25):
    """Cuánto sobresalen del fondo unas frecuencias concretas (las agujas ya conocidas de un paciente).

    En sencillo: en vez de BUSCAR agujas (picos_estrechos()), se MIRA en las frecuencias donde ya se sabe que
    hay una máquina (p. ej. 16 y 28 Hz) y se mide cuánto sobresalen en este trozo. Sirve para la auditoría de
    atajos (F02.04.CHB): si en un trozo el pitido se oye mucho, ¿es más fácil que sea ⏳ o 💤?

    Parámetros:
        frecuencias, exceso_db: salida de espectro_medio() y exceso_sobre_fondo().
        objetivo_hz: frecuencias de las agujas (Hz).
        tolerancia_hz: se mira el máximo a ±tolerancia de cada frecuencia (resolución de 0,25 Hz).

    Devuelve:
        La media, entre las agujas, de cuántos dB sobresale cada una (0 = nada; NaN si no hay agujas).
    """
    if len(objetivo_hz) == 0:
        return np.nan
    return float(np.mean([exceso_db[np.abs(frecuencias - f) <= tolerancia_hz].max() for f in objetivo_hz]))
