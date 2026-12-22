"""
De los clips a la tabla de medidas: 160 números por clip (nivel y variación de 5 bandas en 16 canales).

Motivo para cambiar: que cambie qué se mide de cada clip.

Imagen: fase_03_prediccion/chbmit/img/de_clip_a_medidas.png

En sencillo, con un clip de 🧒 CHB-MIT (60 segundos × 16 canales × 40 frecuencias):
    1. En cada segundo y canal, se juntan las frecuencias de cada banda (delta, theta, alfa, beta, gamma) en un
       número: cuánta potencia tiene esa banda en ese segundo.  -> 60 × 16 × 5
    2. A lo largo de los 60 segundos se resume cada banda y canal con dos números:
         nivel     = la media: cuánta potencia tiene de normal en ese minuto.
         variacion = la desviación típica: cuánto sube y baja de un segundo a otro.
    3. Resultado: 2 medidas × 5 bandas × 16 canales = 160 números por clip.
Los huecos (relleno de clips cortos, canales sin señal) no cuentan. Un canal sin señal en todo el clip queda vacío
(NaN): XGBoost sabe trabajar con huecos sin rellenarlos.
"""

import warnings

import numpy as np

from tfm_comun.adaptador.log_fft import frecuencias
from tfm_comun.dataset.canales import CANALES_BIPOLARES_COMUNES
from tfm_comun.linea_base.parametros import BANDAS_CLIP_HZ, MEDIDAS

FS_CLIPS = 256     # frecuencia de muestreo de la señal de F02.02 (las frecuencias del clip son 1, 2, ..., 40 Hz)


def nombres_medidas(canales=CANALES_BIPOLARES_COMUNES):
    """Nombre de cada columna de la tabla de medidas, en el mismo orden: 'nivel_delta_FP1-F7', ... (160)."""
    return [f'{medida}_{banda}_{canal}' for medida in MEDIDAS for banda in BANDAS_CLIP_HZ for canal in canales]


def columnas_banda(frecuencias_hz=None):
    """Para cada banda, qué columnas de frecuencia del clip le tocan: {'delta': [0, 1, 2], ...}."""
    f = frecuencias(FS_CLIPS) if frecuencias_hz is None else np.asarray(frecuencias_hz)
    return {banda: np.flatnonzero((f >= a - 1e-9) & (f < b - 1e-9)) for banda, (a, b) in BANDAS_CLIP_HZ.items()}


def medidas_de_clips(lfft, normalizacion='ninguna'):
    """Las 160 medidas de cada clip: array float32 (clips, 160), en el orden de nombres_medidas().

    Parámetros:
        lfft: clips (n, pasos, 16, 40) de F02.05, sin normalizar, con NaN en el relleno y en los canales sin señal.
        normalizacion: 'ninguna' (tal cual), 'clip' (al nivel se le resta el nivel medio del clip entero) o
            'clip_canal' (a cada canal, su nivel medio en el clip). La variación no cambia: restar un número a todos
            los segundos no cambia cuánto suben y bajan.
    """
    x = np.asarray(lfft, dtype=np.float32)
    columnas = columnas_banda()
    with np.errstate(all='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore', category=RuntimeWarning)
        # 1) Potencia de cada banda en cada segundo y canal: (n, pasos, canales, bandas)
        por_banda = np.stack([np.nanmean(x[..., c], axis=-1) for c in columnas.values()], axis=-1)
        # 2) Resumen a lo largo del clip: (n, canales, bandas)
        nivel = np.nanmean(por_banda, axis=1)
        variacion = np.nanstd(por_banda, axis=1)
        # 3) Normalizar el nivel, si se pide
        if normalizacion == 'clip':
            nivel = nivel - np.nanmean(x, axis=(1, 2, 3))[:, None, None]
        elif normalizacion == 'clip_canal':
            nivel = nivel - np.nanmean(x, axis=(1, 3))[:, :, None]
        elif normalizacion != 'ninguna':
            raise ValueError(f'normalización {normalizacion!r} no prevista en la línea base')
    # 4) Orden de las columnas: medida, banda, canal (como nombres_medidas())
    nivel = np.transpose(nivel, (0, 2, 1)).reshape(len(x), -1)
    variacion = np.transpose(variacion, (0, 2, 1)).reshape(len(x), -1)
    return np.concatenate([nivel, variacion], axis=1).astype(np.float32)
