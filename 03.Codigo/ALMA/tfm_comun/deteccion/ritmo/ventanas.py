"""El ritmo de una ventana de 4 s en cada canal: frecuencia, regularidad y amplitud.

Motivo para cambiar: que cambie cómo se mide el ritmo.

En sencillo: se compara la señal consigo misma, desplazada un poco (autocorrelación). Si hay un ritmo, al desplazarla
justo un ciclo vuelve a encajar. Cuánto se ha desplazado da la FRECUENCIA; lo bien que encaja, la REGULARIDAD (1 = igual
cada ciclo, 0 = ruido). La regularidad no depende de la amplitud: un ritmo pequeño también cuenta.
"""

import numpy as np

from tfm_comun.deteccion.ritmo import parametros as P


def ritmo(x, fs):
    """x: (n, canales, muestras). Devuelve (n, canales, 3) float32: frecuencia (Hz), regularidad y log10 de la amplitud.

    Canal sin señal: NaN en las tres. Ventana sin ningún ciclo claro: regularidad 0 y frecuencia NaN.
    """
    x, fs = np.asarray(x, np.float32)[..., ::P.REDUCIR], fs / P.REDUCIR
    n = x.shape[-1]
    nfft = 2 * n
    f = np.fft.rfftfreq(nfft, 1 / fs)
    espectro = np.fft.rfft(x - x.mean(axis=-1, keepdims=True), nfft, axis=-1)
    espectro[..., (f < P.PASO_ALTO_HZ) | (f > P.PASO_BAJO_HZ)] = 0
    r = np.fft.irfft(np.abs(espectro) ** 2, nfft, axis=-1)
    energia = r[..., 0]
    con_senal = energia > 1e-6
    ultimo = int(np.floor(fs / P.RITMO_MIN_HZ)) + 1
    primero = int(np.floor(fs / P.RITMO_MAX_HZ))
    # autocorrelación normalizada y sin sesgo (a más desplazamiento, menos muestras se solapan)
    r = r[..., :ultimo + 1] / np.where(con_senal, energia, 1)[..., None] / (1 - np.arange(ultimo + 1) / n)
    # solo cuentan los picos después de pasar por debajo de 0: si no, cualquier señal lenta parecería un ritmo
    pasado = np.maximum.accumulate(r < 0, axis=-1)
    pico = np.zeros(r.shape, bool)
    pico[..., 1:-1] = (r[..., 1:-1] >= r[..., :-2]) & (r[..., 1:-1] > r[..., 2:]) & pasado[..., 1:-1]
    pico[..., :primero] = False
    altura = np.where(pico, r, 0)
    maximo = altura.max(axis=-1)
    hay = (maximo > 0) & con_senal
    # el primer pico casi tan alto como el mayor: así no se confunde un ciclo con dos
    i = np.argmax(altura >= 0.85 * np.where(maximo > 0, maximo, np.inf)[..., None], axis=-1)
    # y de ahí, lo más alto del mismo bulto (el ruido deja picos pequeños en la cuesta)
    lejos = np.arange(ultimo + 1)
    mismo = (lejos >= i[..., None]) & (lejos <= np.ceil(1.25 * i)[..., None]) & pico
    i = np.clip(np.argmax(np.where(mismo, r, -1), axis=-1), 1, ultimo - 1)
    a, b, c = (np.take_along_axis(r, (i + d)[..., None], axis=-1)[..., 0] for d in (-1, 0, 1))
    curva = a - 2 * b + c
    fino = i + np.where(np.abs(curva) > 1e-9, 0.5 * (a - c) / np.where(np.abs(curva) > 1e-9, curva, 1), 0).clip(-0.5, 0.5)
    salida = np.full((*x.shape[:-1], 3), np.nan, np.float32)
    salida[..., 0] = np.where(hay, fs / fino, np.nan)
    salida[..., 1] = np.where(con_senal, np.where(hay, np.clip(b, 0, 1), 0), np.nan)
    salida[..., 2] = np.where(con_senal, 0.5 * np.log10(np.maximum(2 * energia / n, 1e-12)), np.nan) - 0.5 * np.log10(2)
    return salida


def ventanas_en(senal, fs, desde_s, por_parte=400):
    """El ritmo de las ventanas que empiezan en desde_s (n,). Las que no caben enteras: NaN. Devuelve (n, canales, 3)."""
    largo, a = int(P.VENTANA_S * fs), np.round(np.asarray(desde_s, float) * fs).astype(int)
    cabe = (a >= 0) & (a + largo <= senal.shape[1])
    salida = np.full((len(a), senal.shape[0], 3), np.nan, np.float32)
    buenas = np.flatnonzero(cabe)
    for j in range(0, len(buenas), por_parte):
        b = buenas[j:j + por_parte]
        salida[b] = ritmo(senal[:, a[b][:, None] + np.arange(largo)].transpose(1, 0, 2), fs)
    return salida
