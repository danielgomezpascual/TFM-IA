"""
Idea 4: qué dice de cada minuto de calma el detector de crisis de la Fase 4 (F04.21.TUSZ).

Motivo para cambiar: que cambie qué parte del detector se usa o cómo se resume su nota en un minuto.

En sencillo: el detector busca crisis. Aquí se le enseñan minutos SIN crisis y se mira cuánto se le parecen a una. Si antes de una crisis el
cerebro ya "amaga", su nota debería subir.

Se usa tal cual, sin reentrenar: los 5 XGBoost de los pliegues (594 medidas de ritmo y evolución) y la media de los 5. NO se usan sus redes DCRNN:
necesitan lo normal del paciente en los 10 min anteriores, y esa historia no está guardada para todos los minutos.
Dos avisos: aprendió con pacientes de TUSZ, casi todos adultos, y nadie ha comprobado que reconozca crisis en estos niños.
"""

import numpy as np
from scipy.signal import resample_poly

from tfm_comun.deteccion.modelo_general import puntuar
from tfm_comun.deteccion.parametros import SEMILLA_DETECCION
from tfm_comun.deteccion.ritmo.medidas import medidas_nuevas
from tfm_comun.deteccion.ritmo.parametros import RETRASOS_S, VENTANA_S
from tfm_comun.deteccion.ritmo.ventanas import ritmo
from tfm_comun.linea_base.medidas_clip import medidas_de_clips
from tfm_comun.prediccion.cuatro_ideas import parametros as P
from tfm_comun.prediccion.modelos import xgboost_arboles

CLIP_S = 12
RESUMEN = ('media', 'máxima')


def leer_detectores(carpeta, ajustes):
    """Los 5 XGBoost guardados en F04.21.TUSZ."""
    rutas = sorted(carpeta.glob('xgb_pliegue_*.json'))
    assert len(rutas) == 5, f'Hay {len(rutas)} detectores en {carpeta} y tendrían que ser 5.'
    modelos = []
    for ruta in rutas:
        modelo = xgboost_arboles.crear(ajustes, SEMILLA_DETECCION)
        modelo.load_model(ruta)
        modelos.append(modelo)
    return modelos


def medidas_del_detector(onda, lfft, fs, normalizacion):
    """Las 594 medidas de los clips de unos minutos: (minutos, clips, 594).

    onda: (minutos, 16, muestras) en µV, a fs. lfft: los ritmos de esos mismos minutos, (minutos, 60, 16, 40).
    """
    n = len(onda)
    # 1) Las 160 de cada clip y de los de hace 12, 24 y 36 s
    empiezan = sorted({c - s for c in P.CLIPS_S for s in (0, *RETRASOS_S)})
    m = {a: medidas_de_clips(lfft[:, a:a + CLIP_S], normalizacion).astype(np.float32) for a in empiezan}
    # 2) El ritmo en ventanas de 4 s, a los 256 Hz con los que aprendió el detector
    onda = resample_poly(np.asarray(onda, np.float32), P.FS_DETECTOR, int(fs), axis=-1)
    largo = VENTANA_S * P.FS_DETECTOR
    v = ritmo(onda.reshape(n, 16, -1, largo).transpose(0, 2, 1, 3).reshape(-1, 16, largo), P.FS_DETECTOR).reshape(n, -1, 16, 3)      # (minutos, 15 ventanas, 16, 3)
    ventanas = lambda a: v[:, [(a + d) // VENTANA_S for d in range(0, CLIP_S, VENTANA_S)]]
    return np.stack([np.concatenate([m[c], medidas_nuevas(m[c], [m[c - s] for s in RETRASOS_S], ventanas(c), ventanas(c - RETRASOS_S[0]))], axis=1) for c in P.CLIPS_S], axis=1)


def nota_del_detector(modelos, onda, lfft, segundos, fs, normalizacion):
    """(minutos, 2): la nota media y la máxima de los clips de cada minuto, en logit. NaN si el minuto no llega a tener un clip entero."""
    x = medidas_del_detector(onda, lfft, fs, normalizacion)
    p = np.mean([puntuar(modelo, x.reshape(-1, x.shape[-1])) for modelo in modelos], axis=0).reshape(x.shape[:2])
    logit = np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
    entero = np.array(P.CLIPS_S)[None] + CLIP_S <= np.asarray(segundos, float)[:, None] + 1e-6
    hay = entero.any(axis=1)
    media = np.where(entero, logit, 0).sum(1) / np.maximum(entero.sum(1), 1)
    return np.where(hay[:, None], np.stack([media, np.where(entero, logit, -np.inf).max(1)], axis=1), np.nan).astype(np.float32)


def prueba_inventada(modelos, normalizacion, semilla=0):
    """(nota de un EEG inventado tranquilo, nota del mismo con una crisis inventada). La segunda tiene que ser mucho más alta."""
    from tfm_comun.adaptador.log_fft import log_fft_clips
    fs = 200
    onda = np.cumsum(np.random.default_rng(semilla).normal(size=(1, 16, 60 * fs)), axis=-1) * 2
    lento = np.cumsum(np.concatenate([np.zeros((1, 16, fs)), onda], axis=-1), axis=-1)
    onda = onda - (lento[..., fs:] - lento[..., :-fs]) / fs                            # sin la deriva: se resta la media del último segundo
    t = np.arange(60 * fs) / fs
    crisis = onda + np.where(t > 36, (t - 36) * 15, 0) * np.sign(np.sin(2 * np.pi * 5 * t))      # un ritmo de 5 Hz que crece desde el segundo 36
    ondas = np.concatenate([onda, crisis]).astype(np.float32)
    lfft = log_fft_clips(resample_poly(ondas, P.FS_DETECTOR, fs, axis=-1), P.FS_DETECTOR, np.full(2, 60.0))
    return tuple(nota_del_detector(modelos, ondas, lfft, np.full(2, 60.0), fs, normalizacion)[:, 1])
