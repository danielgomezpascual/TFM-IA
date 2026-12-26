"""
Descargas dudosas: posible punta-onda SIN ANOTAR dentro del 💤 interictal (regla sobre la señal, sin mirar el modelo).

Motivo para cambiar: que cambie la regla para decidir qué trozo de 💤 es dudoso.

En sencillo: hay ficheros sin ninguna crisis anotada con brotes de punta-onda a ~3 Hz en todos los canales, iguales a
una ausencia (F03.15.TUSZ). Sin un neurólogo no se sabe si son ausencias o descargas sin importancia, así que no se
usan ni como 🟩 ausencia ni como 💤. Para encontrarlos se usa una regla sencilla y fija, la misma para todos:

    1. potencia_banda(): la potencia de 2-4 Hz de cada segundo y canal (FFT de 1 s, como el adaptador).
    2. segundos_sospechosos(): un segundo es sospechoso si esa potencia es al menos RAZON_FONDO veces la mediana del
       minuto de alrededor en al menos FRACCION_CANALES de los canales con señal. Es "comparado con lo normal de esa
       persona en ese rato": así no depende del volumen del equipo.
    3. descargas(): al menos MIN_DURACION_DUDOSO_S segundos sospechosos seguidos son una descarga (inicio, fin).
    4. tocan(): qué clips se solapan con alguna descarga.
La regla NUNCA mira las notas del modelo: si lo hiciera, quitaría justo sus fallos y la cifra quedaría inflada.
"""

import numpy as np
import pandas as pd


def potencia_banda(senal, fs, banda_hz):
    """Potencia media de la banda en cada segundo y canal: array (canales, segundos). Los segundos incompletos, fuera."""
    senal = np.asarray(senal, dtype=np.float32)
    n = senal.shape[1] // int(fs)
    trozos = senal[:, :n * int(fs)].reshape(senal.shape[0], n, int(fs))
    potencia = np.abs(np.fft.rfft(trozos, axis=-1)) ** 2
    f = np.fft.rfftfreq(int(fs), d=1 / fs)
    return potencia[..., (f >= banda_hz[0]) & (f <= banda_hz[1])].mean(axis=-1)


def segundos_sospechosos(senal, fs, banda_hz, ventana_s, razon, fraccion_canales):
    """Máscara (segundos,) de los segundos sospechosos de punta-onda (regla del docstring del módulo)."""
    p = potencia_banda(senal, fs, banda_hz)
    if p.shape[1] == 0:
        return np.zeros(0, dtype=bool)
    fondo = pd.DataFrame(p.T).rolling(2 * ventana_s + 1, center=True, min_periods=min(20, p.shape[1])).median().to_numpy().T
    con_senal = p.sum(axis=1) > 0
    if not con_senal.any():
        return np.zeros(p.shape[1], dtype=bool)
    alto = p[con_senal] >= razon * np.maximum(fondo[con_senal], 1e-12)
    return alto.mean(axis=0) >= fraccion_canales


def descargas(sospechosos, min_s, desfase_s=0.0):
    """Tramos de al menos min_s segundos sospechosos seguidos: lista de (inicio_s, fin_s), sumando desfase_s
    (dónde empieza la señal analizada dentro del fichero)."""
    tramos, i, m = [], 0, np.asarray(sospechosos, dtype=bool)
    while i < len(m):
        if m[i]:
            j = i
            while j < len(m) and m[j]:
                j += 1
            if j - i >= min_s:
                tramos.append((desfase_s + i, desfase_s + j))
            i = j
        else:
            i += 1
    return tramos


def tocan(desde_s, clip_s, tramos):
    """Máscara de los clips [desde, desde + clip_s) que se solapan con alguna descarga."""
    desde = np.asarray(desde_s, dtype=float)
    toca = np.zeros(len(desde), dtype=bool)
    for a, b in tramos:
        toca |= (desde < b) & (desde + clip_s > a)
    return toca


def descargas_senal(senal, fs, desfase_s=0.0, descarte_inicio_s=0.0):
    """Las descargas de una señal con los parámetros de la rama (parametros.py). descarte_inicio_s: segundos del
    principio del FICHERO que no se miran (arranque del filtro)."""
    from tfm_comun.deteccion.ausencias import parametros as PA
    m = segundos_sospechosos(senal, fs, PA.BANDA_PUNTA_ONDA_HZ, PA.VENTANA_FONDO_S, PA.RAZON_FONDO, PA.FRACCION_CANALES)
    if descarte_inicio_s > desfase_s:
        m[:int(np.ceil(descarte_inicio_s - desfase_s))] = False
    return descargas(m, PA.MIN_DURACION_DUDOSO_S, desfase_s)
