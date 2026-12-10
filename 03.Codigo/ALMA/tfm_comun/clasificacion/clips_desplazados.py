"""Clips "realistas" de cada crisis: 12 s enteros, con el inicio de la crisis en distintos puntos del clip (F04.08.TUSZ).

Motivo para cambiar: que cambie cómo se leen o se cortan los clips desplazados.

Por qué (F04.07.TUSZ): el clasificador aprendió con el clip del neurólogo, que empieza JUSTO en el inicio de la crisis y
se corta al acabar (relleno). En la demo el clip es un trozo de 12 s cualquiera: la crisis puede empezar a mitad y el clip
sigue después del final. Aquí se leen esos clips para enseñárselos.

Cómo, para cada crisis (con la misma cadena que la Fase 2, para que los modelos vean lo mismo):
    EDF (desde 10 s antes del primer clip) ──► montaje TCP, µV, 256 Hz, filtro 0,5-40 Hz + notch (senal/preprocesado.py)
         ──► 16 canales comunes ──► un clip de 12 s por posición (el inicio a 0, 3, 6 y 9 s del principio) ──► log-FFT
Cada clip lleva un nombre propio (<crisis>_p03 = el inicio de la crisis cae a 3 s del principio del clip) y los datos de su
crisis (clase, pliegue, paciente...) para entrenar y examinar igual que con un clip por crisis.
Se guardan en disco (lfft .npy + tabla .csv + origen .json) y se reutilizan si nada ha cambiado.
"""

import json

import numpy as np
import pandas as pd

from tfm_comun.adaptador.canales import elegir_canales
from tfm_comun.adaptador.cortes import cortar
from tfm_comun.adaptador.log_fft import log_fft_clips
from tfm_comun.adaptador.parametros import FORMATO_CLIPS, clip_s
from tfm_comun.clasificacion.clip_ancho import inicio_en_edf
from tfm_comun.dataset.tusz.edf import leer_edf
from tfm_comun.senal.preprocesado import preprocesar_raw
from tfm_comun.senal.remuestreo import FS_OBJETIVO

COLUMNAS_EXTRA = ['crisis_original', 'posicion_s', 'clip_desde_edf_s', 'segundos_crisis_en_clip', 'error']


def clips_de_una_crisis(ruta_edf, inicio_crisis_s, duracion_s, posiciones, calentar_s, corpus='tusz'):
    """Los clips desplazados de una crisis: (lfft (n, 12, 16, 40), tabla con posicion_s, desde, segundos...).

    Parámetros:
        ruta_edf: su EDF. inicio_crisis_s: segundo del EDF en que empieza la crisis. duracion_s: lo que dura.
        posiciones: a cuántos segundos del principio del clip cae el inicio (p. ej. (0, 3, 6, 9)).
    Las posiciones cuyo clip empezaría antes del principio del fichero se saltan.
    """
    largo = clip_s(corpus)
    posiciones = [p for p in posiciones if inicio_crisis_s - p >= 0]
    if not posiciones:
        return None, pd.DataFrame()
    primero = inicio_crisis_s - max(posiciones)
    raw = leer_edf(ruta_edf, max(0.0, primero - calentar_s), inicio_crisis_s - min(posiciones) + largo + 1)
    leido_desde = raw.first_samp / raw.info['sfreq']
    senal, _ = preprocesar_raw(raw)
    comunes = elegir_canales(senal, corpus)
    duracion_leida = comunes.shape[1] / FS_OBJETIVO
    desde = np.array([inicio_crisis_s - p - leido_desde for p in posiciones])          # dentro de lo leído
    validos = np.minimum(largo, duracion_leida - desde)
    cortes = pd.DataFrame({'desde_s': desde, 'segundos_validos': validos})
    lfft = log_fft_clips(cortar(comunes, FS_OBJETIVO, cortes, largo), FS_OBJETIVO, validos)
    tabla = pd.DataFrame({'posicion_s': posiciones, 'clip_desde_edf_s': [inicio_crisis_s - p for p in posiciones],
                          'segundos_validos': validos,
                          'segundos_crisis_en_clip': [float(max(0.0, min(v - p, duracion_s))) for p, v in zip(posiciones, validos)]})
    return lfft, tabla


def leer_clips_desplazados(crisis, edf_de, posiciones, calentar_s, corpus='tusz', progreso=None):
    """Todos los clips desplazados de unas crisis: (tabla, lfft). Una fila por clip, con los datos de su crisis.

    Parámetros:
        crisis: filas de crisis_clasificacion (F04.01), con id_clip (el clip del neurólogo: de su nombre sale el inicio).
        edf_de: {fichero: ruta del EDF} (dataset/tusz/ficheros.indice_edf()).
    Si un EDF no se puede leer, se apunta en 'error' (una fila sin clip) y se sigue.
    """
    partes, lfft_partes, errores = [], [], []
    filas = list(crisis.itertuples(index=False))
    for c in (filas if progreso is None else progreso(filas, desc='clips desplazados')):
        try:
            lfft, tabla = clips_de_una_crisis(edf_de[c.file], inicio_en_edf(c.id_clip), float(c.duracion_s), posiciones,
                                              calentar_s, corpus)
        except Exception as error:                                     # noqa: BLE001 (se apunta y se sigue)
            errores.append({'crisis_original': c.crisis_id, 'error': f'{type(error).__name__}: {error}'[:200]})
            continue
        if lfft is None:
            continue
        datos = pd.DataFrame([c._asdict()] * len(tabla)).drop(columns=['segundos_validos', 'id_clip', 'ruta_clips', 'fila',
                                                                       'clip_desde_s'], errors='ignore')
        tabla = pd.concat([datos.reset_index(drop=True), tabla], axis=1)
        tabla['crisis_original'] = c.crisis_id
        tabla['crisis_id'] = [f'{c.crisis_id}_p{int(p):02d}' for p in tabla.posicion_s]
        tabla['relleno'] = tabla.segundos_validos < clip_s(corpus)
        partes.append(tabla)
        lfft_partes.append(lfft)
    tabla = pd.concat(partes, ignore_index=True) if partes else pd.DataFrame()
    lfft = np.concatenate(lfft_partes) if lfft_partes else np.empty((0,), dtype=np.float16)
    return tabla, lfft, pd.DataFrame(errores, columns=['crisis_original', 'error'])


# ---- Guardar y leer --------------------------------------------------------------------------------------------

def _rutas(carpeta, corpus):
    return {'tabla': carpeta / f'clips_desplazados_{corpus}.csv', 'lfft': carpeta / f'clips_desplazados_{corpus}.npy',
            'errores': carpeta / f'errores_desplazados_{corpus}.csv', 'origen': carpeta / f'origen_desplazados_{corpus}.json'}


def receta(posiciones, calentar_s):
    """Lo que, si cambia, obliga a volver a leer los clips."""
    return {'posiciones_s': list(posiciones), 'calentar_s': calentar_s, 'formato_clips': FORMATO_CLIPS}


def guardar(carpeta, corpus, tabla, lfft, errores, origen):
    carpeta.mkdir(parents=True, exist_ok=True)
    r = _rutas(carpeta, corpus)
    tabla.to_csv(r['tabla'], index=False)
    np.save(r['lfft'], lfft)
    errores.to_csv(r['errores'], index=False)
    r['origen'].write_text(json.dumps(origen, indent=4, ensure_ascii=False, default=str), encoding='utf-8')
    return r


def leer(carpeta, corpus, crisis, origen):
    """(tabla, lfft, errores) guardados si valen (misma receta, misma F04.01 y mismas crisis); si no, None."""
    r = _rutas(carpeta, corpus)
    if not all(x.exists() for x in r.values()):
        return None
    guardado = json.loads(r['origen'].read_text(encoding='utf-8'))
    if json.loads(json.dumps(origen, default=str)) != guardado:
        return None
    tabla = pd.read_csv(r['tabla'], low_memory=False)
    errores = pd.read_csv(r['errores'])
    if set(tabla.crisis_original) | set(errores.crisis_original) != set(crisis.crisis_id):
        return None
    return tabla, np.load(r['lfft']), errores
