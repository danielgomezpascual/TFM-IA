"""Calcular las medidas altas de todas las crisis, guardarlas y volver a leerlas (F04.04.TUSZ).

Motivo para cambiar: que cambie dónde o cómo se guardan las medidas altas.

Por qué se guardan: leer del EDF ~2.100 clips tarda unos minutos. Se calculan una vez y, si nada ha cambiado (mismas
crisis de F04.01, mismo filtro y mismas bandas), se reutilizan.

En disco (carpeta medidas_altas/ del notebook):
    fichas_altas_<corpus>.csv       una fila por crisis: su equipo (montaje, frecuencia), canales válidos, segundos y error
    medidas_altas_<corpus>.npy      float32 (crisis, 96), en el orden de fichas_altas
    espectros_altas_<corpus>.npy    float32 (crisis, 110): log10 medio de 1 a 110 Hz, para la figura
    origen_altas_<corpus>.json      de qué ejecución de F04.01 salen y con qué filtro y bandas, para saber si valen
"""

import json

import numpy as np
import pandas as pd

from tfm_comun.adaptador.parametros import clip_s
from tfm_comun.clasificacion import parametros as P
from tfm_comun.clasificacion.clip_ancho import inicio_en_edf, leer_clip_ancho
from tfm_comun.clasificacion.medidas_altas import frecuencias_espectro, medidas_altas, nombres_medidas_altas


def receta():
    """Todo lo que, si cambia, obliga a recalcular: filtro, bandas y medidas."""
    return {'banda_ancha_hz': list(P.BANDA_ANCHA_HZ), 'orden': P.ORDEN_BANDA_ANCHA, 'notches_hz': list(P.NOTCHES_ANCHOS_HZ),
            'calidad_notch': P.CALIDAD_NOTCH_ANCHO, 'calentar_s': P.CALENTAR_FILTRO_S,
            'referencia_hz': list(P.BANDA_REFERENCIA_HZ), 'bandas_hz': {k: list(v) for k, v in P.BANDAS_ALTAS_HZ.items()},
            'medidas': list(P.MEDIDAS_ALTAS), 'espectro_max_hz': P.FRECUENCIA_MAX_ESPECTRO_HZ}


def calcular(crisis, edf_de, corpus='tusz', progreso=None):
    """Lee del EDF el clip ancho de cada crisis y calcula sus medidas.

    Parámetros:
        crisis: crisis_clasificacion_<corpus>.csv (F04.01), las que se quieran. edf_de: {fichero: ruta} (indice_edf()).
    Devuelve:
        (fichas, medidas, espectros) en el orden de `crisis`. Si un clip no se puede leer, su fila va con NaN y el
        motivo en fichas.error (no se para todo por un fichero).
    """
    n_med, n_esp = len(nombres_medidas_altas()), len(frecuencias_espectro())
    medidas = np.full((len(crisis), n_med), np.nan, np.float32)
    espectros = np.full((len(crisis), n_esp), np.nan, np.float32)
    fichas = []
    filas = list(enumerate(crisis.itertuples(index=False)))
    for i, c in (filas if progreso is None else progreso(filas, desc='clips anchos')):
        ficha = {'crisis_id': c.crisis_id, 'montaje': None, 'fs_original': np.nan, 'canales_validos': 0,
                 'segundos_leidos': 0.0, 'error': ''}
        try:
            ruta = edf_de[c.file]
            ficha['montaje'] = ruta.parent.name                     # edf/<split>/<paciente>/<sesión>/<montaje>/<fichero>.edf
            clip, datos = leer_clip_ancho(ruta, inicio_en_edf(c.id_clip), clip_s(corpus), c.segundos_validos)
            ficha.update(datos)
            medidas[i], espectros[i] = medidas_altas(clip)
        except Exception as e:                                       # noqa: BLE001 (se apunta y se sigue)
            ficha['error'] = f'{type(e).__name__}: {e}'[:200]
        fichas.append(ficha)
    return pd.DataFrame(fichas), medidas, espectros


def _rutas(carpeta, corpus):
    return {'fichas': carpeta / f'fichas_altas_{corpus}.csv', 'medidas': carpeta / f'medidas_altas_{corpus}.npy',
            'espectros': carpeta / f'espectros_altas_{corpus}.npy', 'origen': carpeta / f'origen_altas_{corpus}.json'}


def guardar(carpeta, corpus, fichas, medidas, espectros, origen):
    """Guarda las cuatro piezas. origen: dict con la fecha de F04.01 (se le añade la receta)."""
    carpeta.mkdir(parents=True, exist_ok=True)
    rutas = _rutas(carpeta, corpus)
    fichas.to_csv(rutas['fichas'], index=False)
    np.save(rutas['medidas'], medidas)
    np.save(rutas['espectros'], espectros)
    rutas['origen'].write_text(json.dumps({**origen, **receta()}, indent=4, ensure_ascii=False), encoding='utf-8')
    return rutas


def leer(carpeta, corpus, crisis, origen):
    """(fichas, medidas, espectros) guardados, en el orden de `crisis`, si valen; si no, None (hay que calcularlos).

    Valen si existen las cuatro piezas, salen de la misma ejecución de F04.01 con la misma receta y están todas las crisis.
    """
    rutas = _rutas(carpeta, corpus)
    if not all(r.exists() for r in rutas.values()):
        return None
    guardado = json.loads(rutas['origen'].read_text(encoding='utf-8'))
    esperado = json.loads(json.dumps({**origen, **receta()}))
    if any(guardado.get(k) != v for k, v in esperado.items()):
        return None
    fichas = pd.read_csv(rutas['fichas'], keep_default_na=False, na_values=[''])
    posicion = pd.Series(np.arange(len(fichas)), index=fichas.crisis_id)
    if not crisis.crisis_id.isin(posicion.index).all():
        return None
    filas = posicion.loc[crisis.crisis_id].to_numpy()
    fichas = fichas.iloc[filas].reset_index(drop=True)
    fichas['error'] = fichas.error.fillna('')
    return fichas, np.load(rutas['medidas'])[filas], np.load(rutas['espectros'])[filas]
