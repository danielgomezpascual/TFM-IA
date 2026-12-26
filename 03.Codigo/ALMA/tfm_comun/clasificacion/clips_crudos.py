"""Los clips de 12 s como señal (no como log-FFT), a 200 Hz, que es lo que espera CBraMod (F05.25.TUSZ).

Motivo para cambiar: que cambie cómo se leen o se preparan los clips para CBraMod.

Nuestros modelos ven la log-FFT de cada segundo. CBraMod quiere la señal tal cual, a 200 Hz y en µV/100 (así se
preentrenó). Para que vea EXACTAMENTE los mismos 12 s que los demás modelos, cada clip empieza donde su clip de F05.08
(clip_desde_edf_s) y sale de la misma cadena que la Fase 2:
    EDF (desde 10 s antes del primer clip de la crisis) ──► montaje TCP, µV, 256 Hz, 0,5-40 Hz + notch (senal/preprocesado.py)
         ──► 16 canales comunes ──► 12 s ──► de 256 a 200 Hz (×25/32, con su filtro) ──► µV/100 ──► (16, 12, 200)
Si el fichero se acaba antes, el resto queda a 0 (relleno), como en nuestras redes.

Diferencia con el preentreno, a contar en la memoria: CBraMod aprendió con 0,3-75 Hz y referencia común; aquí entra 0,5-40 Hz
y montaje bipolar (el mismo que usaron sus autores para TUEV). Se mantiene nuestra cadena para que todos los modelos vean lo mismo.
Se lee cada EDF una sola vez por crisis y se guarda en disco (unos 650 MB).
"""

import json

import numpy as np
import pandas as pd
from scipy.signal import resample_poly

from tfm_comun.adaptador.canales import elegir_canales
from tfm_comun.adaptador.cortes import cortar
from tfm_comun.adaptador.log_fft import log_fft_clips
from tfm_comun.adaptador.parametros import FORMATO_CLIPS, clip_s
from tfm_comun.clasificacion.cbramod_red import ESCALA_UV, MUESTRAS, PASOS
from tfm_comun.clasificacion.parametros import CALENTAR_DESPLAZADOS_S
from tfm_comun.dataset.tusz.edf import leer_edf
from tfm_comun.senal.preprocesado import preprocesar_raw
from tfm_comun.senal.remuestreo import FS_OBJETIVO

FS_CBRAMOD = 200
RECETA = {'fs': FS_CBRAMOD, 'escala_uv': ESCALA_UV, 'clip_s': PASOS, 'calentar_s': CALENTAR_DESPLAZADOS_S, 'formato_clips': FORMATO_CLIPS,
          'empieza': 'clip_desde_edf_s de F05.08'}


def a_cbramod(clips_256):
    """(n, 16, 12 × 256) a 256 Hz en µV -> (n, 16, 12, 200) a 200 Hz en µV/100, float16."""
    x = resample_poly(np.asarray(clips_256, np.float64), FS_CBRAMOD, FS_OBJETIVO, axis=-1)          # 256 -> 200 Hz
    n, c, _ = x.shape
    return (x[..., :PASOS * MUESTRAS] / ESCALA_UV).reshape(n, c, PASOS, MUESTRAS).astype(np.float16)


def clips_de_una_crisis(ruta_edf, desde_edf_s):
    """(señal para CBraMod (n, 16, 12, 200), segundos con señal, log-FFT de los mismos 12 s) de los clips de UNA crisis."""
    desde_edf_s = np.asarray(desde_edf_s, float)
    largo = clip_s('tusz')
    raw = leer_edf(ruta_edf, max(0.0, desde_edf_s.min() - CALENTAR_DESPLAZADOS_S), desde_edf_s.max() + largo + 1)
    leido_desde = raw.first_samp / raw.info['sfreq']
    comunes = elegir_canales(preprocesar_raw(raw)[0], 'tusz')
    desde = desde_edf_s - leido_desde
    validos = np.clip(comunes.shape[1] / FS_OBJETIVO - desde, 0, largo)
    trozos = cortar(comunes, FS_OBJETIVO, pd.DataFrame({'desde_s': desde, 'segundos_validos': validos}), largo)
    return a_cbramod(trozos), validos, log_fft_clips(trozos, FS_OBJETIVO, validos)


def _parecido(a, b):
    """Diferencia media (log10) entre dos log-FFT del mismo clip, en lo que tienen las dos."""
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    ambos = np.isfinite(a) & np.isfinite(b)
    return float(np.abs(a - b)[ambos].mean()) if ambos.any() else np.nan


def leer_clips(clips, edf_de, lfft_12, progreso=lambda x, **k: x):
    """(señal (len(clips), 16, 12, 200), tabla) en el orden de clips. tabla: crisis_id, segundos_validos, parecido_12s, error.
    parecido_12s compara la log-FFT de lo leído con la de F05.08: tiene que ser casi 0 (si no, no son los mismos 12 s)."""
    clips = clips.reset_index(drop=True)
    x = np.zeros((len(clips), 16, PASOS, MUESTRAS), np.float16)
    tabla = pd.DataFrame({'crisis_id': clips.crisis_id, 'segundos_validos': 0.0, 'parecido_12s': np.nan, 'error': ''})
    for _, g in progreso(list(clips.groupby('crisis_original', sort=False)), desc='crisis'):
        try:
            senal, validos, lfft = clips_de_una_crisis(edf_de[g.file.iloc[0]], g.clip_desde_edf_s)
        except Exception as error:                                                # noqa: BLE001 (se apunta y se sigue)
            tabla.loc[g.index, 'error'] = f'{type(error).__name__}: {error}'[:200]
            continue
        x[g.index] = senal
        tabla.loc[g.index, 'segundos_validos'] = validos
        tabla.loc[g.index, 'parecido_12s'] = [_parecido(lfft[i], lfft_12[j]) for i, j in enumerate(g.index)]
    return x, tabla


def preparar(clips, edf_de, lfft_12, carpeta, progreso=lambda x, **k: x):
    """Como leer_clips(), pero la segunda vez lo lee de disco (si son los mismos clips y la misma receta). Devuelve (x, tabla, ya_estaban)."""
    rutas = {'x': carpeta / 'clips_cbramod_tusz.npy', 'tabla': carpeta / 'clips_cbramod_tusz.csv', 'origen': carpeta / 'origen_cbramod_tusz.json'}
    origen = {**RECETA, 'clips': int(len(clips))}
    if all(r.exists() for r in rutas.values()) and json.loads(rutas['origen'].read_text(encoding='utf-8')) == origen:
        tabla = pd.read_csv(rutas['tabla'], keep_default_na=False, na_values=[''])
        tabla['error'] = tabla.error.fillna('')
        if np.array_equal(tabla.crisis_id.to_numpy(str), clips.crisis_id.to_numpy(str)):
            return np.load(rutas['x']), tabla, True
    x, tabla = leer_clips(clips, edf_de, lfft_12, progreso)
    carpeta.mkdir(parents=True, exist_ok=True)
    np.save(rutas['x'], x)
    tabla.to_csv(rutas['tabla'], index=False)
    rutas['origen'].write_text(json.dumps(origen, indent=4, ensure_ascii=False), encoding='utf-8')
    return x, tabla, False
