"""Los clips de 12 s que el detector le pasaría al clasificador, leídos del EDF (F05.16.TUSZ).

Motivo para cambiar: que cambie de dónde salen esos clips o cómo se leen.

Las posiciones son las que guardó F05.07.TUSZ en 🟡 dev (versiones_clip_dev_tusz.csv):
    detector   el primer clip de la primera alarma que toca la crisis (solo las crisis que vio el detector)
    rejilla    el clip del examen en continuo donde cae el inicio de la crisis (todas las crisis)
Se vuelven a leer del EDF, con la misma cadena que los clips desplazados de F05.08, porque las carpetas de clips de la Fase 4
se han rehecho desde entonces. Las alarmas son las del detector de F05.07, no las del definitivo (F04.21).
"""

import numpy as np
import pandas as pd

from tfm_comun.adaptador.canales import elegir_canales
from tfm_comun.adaptador.cortes import cortar
from tfm_comun.adaptador.log_fft import log_fft_clips
from tfm_comun.adaptador.parametros import clip_s
from tfm_comun.clasificacion.parametros import CALENTAR_DESPLAZADOS_S
from tfm_comun.dataset.tusz.edf import leer_edf
from tfm_comun.entorno.rutas import carpeta_corpus
from tfm_comun.senal.preprocesado import preprocesar_raw
from tfm_comun.senal.remuestreo import FS_OBJETIVO

VERSIONES = {'alarma': 'detector', 'continuo': 'rejilla'}         # nombre del examen -> versión en F05.07


def ruta_posiciones(corpus='tusz'):
    return carpeta_corpus(5, corpus) / '07_desde_detector' / f'versiones_clip_dev_{corpus}.csv'


def filas_de(examen, crisis, corpus='tusz'):
    """Las crisis de ese examen con la posición de su clip. crisis: las de F05.01, ya en 3 clases."""
    v = pd.read_csv(ruta_posiciones(corpus), low_memory=False)
    v = v[v.version == VERSIONES[examen]][['crisis_id', 'clip_desde_s', 'segundos_validos', 'segundos_crisis_en_clip', 'retraso_aviso_s']]
    datos = crisis[['crisis_id', 'split', 'patient', 'file', 'tipo', 'clase_tang', 'pliegue']]
    return datos.merge(v, on='crisis_id', validate='one_to_one').sort_values('crisis_id').reset_index(drop=True)


def _un_clip(ruta_edf, desde_s, corpus):
    largo = clip_s(corpus)
    raw = leer_edf(ruta_edf, max(0.0, desde_s - CALENTAR_DESPLAZADOS_S), desde_s + largo + 1)
    leido_desde = raw.first_samp / raw.info['sfreq']
    senal, _ = preprocesar_raw(raw)
    comunes = elegir_canales(senal, corpus)
    desde = np.array([desde_s - leido_desde])
    validos = np.minimum(largo, comunes.shape[1] / FS_OBJETIVO - desde)
    return log_fft_clips(cortar(comunes, FS_OBJETIVO, pd.DataFrame({'desde_s': desde, 'segundos_validos': validos}), largo), FS_OBJETIVO, validos)[0], float(validos[0])


def leer_clips(filas, edf_de, guardar_en, corpus='tusz', progreso=lambda x, **k: x):
    """(filas con sus segundos reales, clips (n, 12, 16, 40)). Se guardan: la segunda vez se leen de disco."""
    ruta, ruta_tabla = guardar_en.with_suffix('.npy'), guardar_en.with_suffix('.csv')
    if ruta.exists() and ruta_tabla.exists():
        t = pd.read_csv(ruta_tabla, low_memory=False)
        if t.crisis_id.equals(filas.crisis_id) and np.allclose(t.clip_desde_s, filas.clip_desde_s):
            return t, np.load(ruta)
    clips, segundos = [], []
    for f in progreso(list(filas.itertuples()), desc=f'Leyendo {guardar_en.name}'):
        clip, validos = _un_clip(edf_de[f.file], float(f.clip_desde_s), corpus)
        clips.append(clip)
        segundos.append(validos)
    filas = filas.assign(segundos_validos=segundos, relleno=np.array(segundos) < clip_s(corpus))
    clips = np.stack(clips)
    np.save(ruta, clips)
    filas.to_csv(ruta_tabla, index=False)
    return filas, clips
