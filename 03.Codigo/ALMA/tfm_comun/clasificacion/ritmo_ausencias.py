"""Medidas del ritmo de las ausencias que NO dependen de la fuerza de la señal (F05.18.TUSZ).

Motivo para cambiar: que cambie cómo se mide el ritmo de punta-onda de un clip.

Una ausencia típica es un ritmo de unos 3 Hz, muy regular, en casi toda la cabeza a la vez. Aquí se mide ESO, no lo alta que es
la onda: multiplicar el clip por cualquier número da exactamente las mismas medidas. Se mira en ventanas de 4 s (cada segundo
empieza una), porque muchas ausencias duran 5 s y en el clip entero se diluirían; con 4 s se distingue 3,00 de 3,25 Hz (la
log-FFT de los modelos solo ve de 1 en 1 Hz).

    ritmo_de_clips(clips) -> una fila de 15 medidas por clip (NOMBRES, en ese orden; PREGUNTA las explica)
"""

import numpy as np

from tfm_comun.dataset.canales import CANALES_BIPOLARES_COMUNES
from tfm_comun.senal.remuestreo import FS_OBJETIVO

VENTANA_S, BANDA_RITMO_HZ, BANDA_TOTAL_HZ, ANCHO_HZ = 4, (2.0, 5.0), (1.0, 30.0), 0.5
PREGUNTA = {
    'hz': '¿a qué velocidad va el ritmo? (Hz)',
    'domina': '¿qué parte de la señal es ese ritmo?',
    'armonicos': '¿y contando sus múltiplos? (la forma picuda de la punta-onda)',
    'destaca': '¿sobresale mucho de los ritmos vecinos?',
    'canales': '¿en cuántos canales es el ritmo principal?',
    'juntos': '¿van todos los canales a la vez?',
    'regular': '¿cada onda se parece a la anterior?',
    'brote': '¿aparece de golpe frente al resto del clip?',
    'delante': '¿es más fuerte delante que detrás?',
}
MEDIAS = ('domina', 'armonicos', 'canales', 'juntos', 'regular')
NOMBRES = [*PREGUNTA, *(f'{m}_media' for m in MEDIAS), 'parte_del_clip']
_DELANTE = np.array([c.startswith('FP') for c in CANALES_BIPOLARES_COMUNES])
_DETRAS = np.array([c.endswith(('O1', 'O2')) for c in CANALES_BIPOLARES_COMUNES])


def _un_clip(clip):
    n, paso = VENTANA_S * FS_OBJETIVO, FS_OBJETIVO
    vivos = clip.std(axis=1) > 0
    inicios = [i for i in range(0, clip.shape[1] - n + 1, paso) if np.abs(clip[:, i:i + n]).sum() > 0]
    if vivos.sum() < 2 or not inicios:
        return np.full(len(NOMBRES), np.nan, np.float32)
    v = np.stack([clip[vivos, i:i + n] for i in inicios])                                  # (ventanas, canales, muestras)
    v = (v - v.mean(-1, keepdims=True)) * np.hanning(n)
    f = np.fft.rfftfreq(n, 1 / FS_OBJETIVO)
    x = np.fft.rfft(v, axis=-1)
    total = (f >= BANDA_TOTAL_HZ[0]) & (f <= BANDA_TOTAL_HZ[1])
    pot = np.abs(x) ** 2 * total
    fuerza = pot.sum(-1)                                                                   # (ventanas, canales)
    fuerza = np.maximum(fuerza, fuerza.max() * 1e-9)
    p = pot / fuerza[..., None]                                                            # cada canal pesa lo mismo
    s = p.mean(1)
    rango, lento = np.flatnonzero((f >= BANDA_RITMO_HZ[0]) & (f <= BANDA_RITMO_HZ[1])), np.flatnonzero((f >= 1) & (f <= 8))
    pico = rango[s[:, rango].argmax(1)]
    hz = f[pico]
    acf = np.fft.irfft(pot, axis=-1)
    filas = []
    for w in range(len(v)):
        def cerca(de):
            return np.abs(f - de) <= ANCHO_HZ + 1e-9
        b = cerca(hz[w])
        armonicos = b | cerca(2 * hz[w]) | cerca(3 * hz[w])
        xb = x[w][:, b]
        xb = xb / np.maximum(np.linalg.norm(xb, axis=1, keepdims=True), 1e-12)
        sv = np.linalg.svd(xb, compute_uv=False) ** 2
        r = np.arange(int(FS_OBJETIVO / hz[w] * 0.85), int(FS_OBJETIVO / hz[w] * 1.15) + 1)
        filas.append((hz[w], s[w, b].sum(), s[w, armonicos].sum(), np.log10(s[w, pico[w]] / np.median(s[w, lento])),
                      (np.abs(f[lento[p[w][:, lento].argmax(1)]] - hz[w]) <= ANCHO_HZ).mean(), sv[0] / sv.sum(),
                      np.median(acf[w][:, r].max(1) / np.maximum(acf[w][:, 0], 1e-12)),
                      np.median(np.log10(fuerza[w] / fuerza.min(0)))))
    t = np.array(filas)
    mejor = int((t[:, 2] * t[:, 4] * t[:, 5]).argmax())                                    # la ventana que más parece punta-onda
    amp = np.full(len(clip), np.nan)
    amp[vivos] = np.sqrt(fuerza[mejor])
    hay = np.isfinite(amp[_DELANTE]).any() and np.isfinite(amp[_DETRAS]).any()
    delante = np.log10(np.nanmean(amp[_DELANTE]) / np.nanmean(amp[_DETRAS])) if hay else 0.0
    col = {m: i for i, m in enumerate(PREGUNTA)}
    parecidas = (t[:, col['canales']] >= 0.5) & (np.abs(hz - hz[mejor]) <= ANCHO_HZ)
    return np.r_[t[mejor], delante, [t[:, col[m]].mean() for m in MEDIAS], parecidas.mean()].astype(np.float32)


def ritmo_de_clips(clips):
    """clips: (n, 16 canales, muestras a 256 Hz). Devuelve (n, 15), en el orden de NOMBRES."""
    return np.stack([_un_clip(np.asarray(c, np.float64)) for c in clips])
