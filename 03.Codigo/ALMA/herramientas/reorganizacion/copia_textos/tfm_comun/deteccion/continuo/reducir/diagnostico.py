"""
¿De dónde salen las falsas alarmas? (F03.08.TUSZ): amplitud y espectro medio de los clips que las provocan, frente a
los de crisis y los normales.

Motivo para cambiar: que cambie cómo se describen los clips de las falsas alarmas.

En sencillo: si los clips de las falsas alarmas tienen picos enormes o mucha energía en frecuencias altas, son
artefactos (movimiento, músculo); si se parecen a una crisis lenta (mucha energía en delta), son "casi crisis" y
solo se arreglarían reentrenando con ellos.
"""

import numpy as np
import pandas as pd

from tfm_comun.adaptador.disco import cargar_clips
from tfm_comun.adaptador.log_fft import frecuencias
from tfm_comun.deteccion.continuo.parametros import CLIP_S
from tfm_comun.senal.remuestreo import FS_OBJETIVO


def clips_de_alarmas(clips, al_marcadas, solo_falsas=True):
    """Los clips (índices de `clips`) que caen dentro de alguna alarma (por defecto, solo de las falsas)."""
    al = al_marcadas[al_marcadas.falsa] if solo_falsas else al_marcadas
    dentro = np.zeros(len(clips), bool)
    desde = clips.clip_desde_s.to_numpy(float)
    for f, g in al.groupby('file'):
        en = (clips.file == f).to_numpy()
        for a in g.itertuples():
            dentro |= en & (desde >= a.inicio_s - CLIP_S + 1e-6) & (desde < a.fin_s)
    return np.flatnonzero(dentro)


def espectro_medio(clips, indices, ruta_clips, maximo=3000, semilla=0):
    """El espectro medio (log-FFT media de todos los segundos y canales) de unos clips. Si son muchos, una muestra.

    Devuelve: Serie frecuencia (Hz) -> log-potencia media.
    """
    indices = np.asarray(indices)
    if len(indices) > maximo:
        indices = np.random.default_rng(semilla).choice(indices, maximo, replace=False)
    sub = clips.iloc[np.sort(indices)]
    sub = sub[sub.segundos_validos >= CLIP_S - 1e-6]                 # solo clips completos (sin relleno)
    f = frecuencias(FS_OBJETIVO)
    suma, n = np.zeros(len(f)), np.zeros(len(f))
    for ruta, g in sub.groupby('ruta_clips'):
        x = np.asarray(cargar_clips(ruta_clips / ruta, g.fila.tolist()), dtype=np.float32)   # (clips, 12, 16, 40)
        m = x.reshape(-1, x.shape[-1])
        valido = np.isfinite(m)                                       # canales sin señal se guardan como NaN
        suma += np.where(valido, m, 0).sum(axis=0)
        n += valido.sum(axis=0)
    return pd.Series(np.where(n > 0, suma / np.maximum(n, 1), np.nan), index=f, name='log_potencia')
