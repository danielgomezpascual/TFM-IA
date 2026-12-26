"""Del EDF a lo que SeizureTransformer espera.

Motivo para cambiar: que cambie cómo se prepara el EEG para la red externa.

    EDF ──► 19 electrodos sueltos ──► menos la media de los 19 ──► 256 Hz ──► escala (media 0, desviación 1)
        ──► ventanas de 60 s ──► filtros (0,5-120 Hz, y fuera 1 y 60 Hz)

No valen los 16 canales del resto del TFM: son restas entre dos electrodos, y de ellas no se puede volver atrás.
"""

import numpy as np
import torch
from scipy.signal import butter, iirnotch, lfilter

from tfm_comun.dataset.tusz.edf import leer_edf
from tfm_comun.deteccion.externa import parametros as P
from tfm_comun.senal.remuestreo import FS_OBJETIVO, remuestrear

MUESTRAS = P.VENTANA_S * FS_OBJETIVO


def leer_electrodos(ruta_edf):
    """(señal, electrodos que faltan): matriz (19 × muestras a 256 Hz) en µV, menos la media. El que falte va a cero."""
    raw = leer_edf(ruta_edf)
    hay = [e for e in P.ELECTRODOS if e in raw.ch_names]
    x = np.zeros((len(P.ELECTRODOS), raw.n_times))
    x[[P.ELECTRODOS.index(e) for e in hay]] = 1e6 * raw.get_data(picks=hay)
    x[[P.ELECTRODOS.index(e) for e in hay]] -= x.sum(axis=0) / max(len(hay), 1)
    return remuestrear(x, raw.info['sfreq']).astype(np.float32), [e for e in P.ELECTRODOS if e not in hay]


def escala_entera(x):
    """Media y desviación de cada electrodo con TODA la grabación (como sus autores: usa datos del futuro)."""
    return x.mean(axis=1, keepdims=True, dtype=float), x.std(axis=1, keepdims=True, dtype=float)


def escala_hasta(x, muestras):
    """Media y desviación de cada electrodo con lo grabado hasta cada momento: dos matrices (momentos × 19 × 1)."""
    n = np.asarray(muestras)
    suma, cuadrados = np.cumsum(x, axis=1, dtype=float)[:, n - 1], np.cumsum(np.square(x, dtype=float), axis=1)[:, n - 1]
    media = suma / n
    return media.T[..., None], np.sqrt(np.maximum(cuadrados / n - media ** 2, 0)).T[..., None]


def escalar(trozo, media, desviacion):
    """Media 0 y desviación 1. Un electrodo plano se queda a cero."""
    return np.where(desviacion > 1e-6, (trozo - media) / np.maximum(desviacion, 1e-6), 0).astype(np.float32)


class Filtros:
    """Los filtros de sus autores, hechos en la GPU. Cada ventana se filtra sola, desde cero, como al aprender.

    Filtrar equivale a sumar "ecos" de la señal. Se calculan los ecos una vez y se aplican con la FFT, a todas las
    ventanas a la vez: el resultado es el mismo que con scipy.signal.lfilter y va mucho más rápido.
    """

    def __init__(self, dispositivo):
        eco = np.r_[1.0, np.zeros(MUESTRAS - 1)]
        eco = lfilter(*butter(P.ORDEN_PASO_BANDA, P.PASO_BANDA_HZ, btype='bandpass', fs=FS_OBJETIVO), eco)
        for hz in P.MUESCAS_HZ:
            eco = lfilter(*iirnotch(hz, P.CALIDAD_MUESCA, fs=FS_OBJETIVO), eco)
        self.eco = torch.fft.rfft(torch.tensor(eco, dtype=torch.float32, device=dispositivo), 2 * MUESTRAS)

    def __call__(self, ventanas):
        return torch.fft.irfft(torch.fft.rfft(ventanas, 2 * MUESTRAS) * self.eco, 2 * MUESTRAS)[..., :MUESTRAS]
