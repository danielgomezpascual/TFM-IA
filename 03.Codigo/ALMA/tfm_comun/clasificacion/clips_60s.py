"""Clips de 60 s que empiezan donde empiezan los de 12 s (F05.23.TUSZ).

Motivo para cambiar: que cambie cómo se leen o se cortan los clips largos.

Por qué: NeuroGNN y Tang usan clips de 60 s en el artículo. Para que lo ÚNICO que cambie frente a F05.22.TUSZ sea la
duración, cada clip de 60 s empieza en el mismo segundo del EDF que su clip de 12 s (F05.08.TUSZ, columna clip_desde_edf_s):
    clip de 12 s:  |== 12 s ==|
    clip de 60 s:  |== 12 s ==|================ 48 s más ================|
Los primeros 12 s son los mismos; los otros 48 s dejan ver cómo sigue la crisis (o lo que viene después, si acaba antes).

Misma cadena que la Fase 2 y que clips_desplazados.py, para que la red vea lo mismo:
    EDF (desde 10 s antes del primer clip de la crisis) ──► montaje TCP, µV, 256 Hz, 0,5-40 Hz + notch
         ──► 16 canales comunes ──► 60 s desde cada inicio ──► log-FFT de cada segundo (60, 16, 40)
Si el fichero se acaba antes de los 60 s, el resto queda vacío (relleno), como en los clips de 12 s.
Se lee cada EDF una sola vez por crisis. Se guarda en disco y la segunda vez se lee de ahí (unos 650 MB).
"""

import json

import numpy as np
import pandas as pd

from tfm_comun.adaptador.canales import elegir_canales
from tfm_comun.adaptador.cortes import cortar
from tfm_comun.adaptador.log_fft import log_fft_clips
from tfm_comun.adaptador.parametros import FORMATO_CLIPS
from tfm_comun.clasificacion.parametros import CALENTAR_DESPLAZADOS_S
from tfm_comun.dataset.tusz.edf import leer_edf
from tfm_comun.senal.preprocesado import preprocesar_raw
from tfm_comun.senal.remuestreo import FS_OBJETIVO

LARGO_S = 60
RECETA = {'largo_s': LARGO_S, 'calentar_s': CALENTAR_DESPLAZADOS_S, 'formato_clips': FORMATO_CLIPS, 'empieza': 'clip_desde_edf_s de F05.08'}


def clips_de_una_crisis(ruta_edf, desde_edf_s, duracion_s, posiciones):
    """(lfft (n, 60, 16, 40), segundos con señal, segundos de crisis dentro) de los clips de UNA crisis.

    Parámetros:
        desde_edf_s: segundo del EDF en que empieza cada clip. posiciones: a cuántos segundos del principio cae el inicio de la crisis.
    """
    desde_edf_s = np.asarray(desde_edf_s, float)
    raw = leer_edf(ruta_edf, max(0.0, desde_edf_s.min() - CALENTAR_DESPLAZADOS_S), desde_edf_s.max() + LARGO_S + 1)
    leido_desde = raw.first_samp / raw.info['sfreq']
    comunes = elegir_canales(preprocesar_raw(raw)[0], 'tusz')
    desde = desde_edf_s - leido_desde                                             # dentro de lo leído
    validos = np.clip(comunes.shape[1] / FS_OBJETIVO - desde, 0, LARGO_S)
    cortes = pd.DataFrame({'desde_s': desde, 'segundos_validos': validos})
    lfft = log_fft_clips(cortar(comunes, FS_OBJETIVO, cortes, LARGO_S), FS_OBJETIVO, validos)
    en_clip = [float(max(0.0, min(v - p, duracion_s))) for p, v in zip(posiciones, validos)]
    return lfft, validos, np.array(en_clip)


def leer_clips(clips, edf_de, progreso=lambda x, **k: x):
    """(lfft (len(clips), 60, 16, 40), tabla) en el orden de clips. tabla: crisis_id, segundos_validos_60, segundos_crisis_60, error.

    Parámetros:
        clips: los clips desplazados de F05.08 (clips_aprendizaje()), con file, crisis_original, clip_desde_edf_s, posicion_s y duracion_s.
        edf_de: {fichero: ruta del EDF} (dataset/tusz/ficheros.indice_edf()).
    Si un EDF no se puede leer, sus clips quedan vacíos (NaN) y se apunta el error: el notebook lo enseña y para.
    """
    clips = clips.reset_index(drop=True)
    lfft = np.full((len(clips), LARGO_S, 16, 40), np.nan, np.float16)
    tabla = pd.DataFrame({'crisis_id': clips.crisis_id, 'segundos_validos_60': 0.0, 'segundos_crisis_60': 0.0, 'error': ''})
    for _, g in progreso(list(clips.groupby('crisis_original', sort=False)), desc='crisis'):
        try:
            x, validos, en_clip = clips_de_una_crisis(edf_de[g.file.iloc[0]], g.clip_desde_edf_s, float(g.duracion_s.iloc[0]), g.posicion_s)
        except Exception as error:                                                # noqa: BLE001 (se apunta y se sigue)
            tabla.loc[g.index, 'error'] = f'{type(error).__name__}: {error}'[:200]
            continue
        lfft[g.index] = x
        tabla.loc[g.index, 'segundos_validos_60'] = validos
        tabla.loc[g.index, 'segundos_crisis_60'] = en_clip
    return lfft, tabla


def preparar(clips, edf_de, carpeta, progreso=lambda x, **k: x):
    """Como leer_clips(), pero la segunda vez lo lee de disco (si son los mismos clips y la misma receta)."""
    rutas = {'lfft': carpeta / 'clips_60s_tusz.npy', 'tabla': carpeta / 'clips_60s_tusz.csv', 'origen': carpeta / 'origen_60s_tusz.json'}
    origen = {**RECETA, 'clips': int(len(clips))}
    if all(r.exists() for r in rutas.values()) and json.loads(rutas['origen'].read_text(encoding='utf-8')) == origen:
        tabla = pd.read_csv(rutas['tabla'], keep_default_na=False)
        if np.array_equal(tabla.crisis_id.to_numpy(str), clips.crisis_id.to_numpy(str)):
            return np.load(rutas['lfft']), tabla, True
    lfft, tabla = leer_clips(clips, edf_de, progreso)
    carpeta.mkdir(parents=True, exist_ok=True)
    np.save(rutas['lfft'], lfft)
    tabla.to_csv(rutas['tabla'], index=False)
    rutas['origen'].write_text(json.dumps(origen, indent=4, ensure_ascii=False), encoding='utf-8')
    return lfft, tabla, False


def parecido_con_12s(lfft_60, lfft_12):
    """Por clip, la diferencia media (en log10) entre los 12 primeros segundos del clip de 60 s y su clip de 12 s.
    Tiene que ser casi 0: si no, los clips no empiezan donde deben. (Solo cambia un poco el filtro al leer más EEG.)"""
    a, b = np.asarray(lfft_60[:, :lfft_12.shape[1]], np.float32), np.asarray(lfft_12, np.float32)
    ambos = np.isfinite(a) & np.isfinite(b)
    with np.errstate(all='ignore'):
        return np.where(ambos, np.abs(a - b), 0).sum(axis=(1, 2, 3)) / np.maximum(ambos.sum(axis=(1, 2, 3)), 1)
