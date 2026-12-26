"""Las tres versiones del clip de cada crisis (F04.07 y F04.08.TUSZ): la del neurólogo, la del continuo y la del detector.

Motivo para cambiar: que cambie qué clip representa a una crisis cuando no lo elige el neurólogo.

En sencillo, de más ayuda a menos:
    neurologo  el clip de F04.01: empieza JUSTO en el inicio que marcó el neurólogo y se corta donde marcó el final (si
               la crisis dura menos de 12 s, el resto es relleno). Es como clasificar con la respuesta medio puesta.
    rejilla    el clip de 12 s del examen en continuo (F03.06) donde cae el inicio marcado. Los clips del continuo van
               seguidos (10-22 s, 22-34 s...), así que el inicio puede caer en cualquier punto del clip, y el clip no se
               corta al acabar la crisis. Todavía se usa la marca del neurólogo para saber cuál es.
    detector   el clip del continuo con el que salta la PRIMERA alarma del detector oficial que toca la crisis: lo que
               haría la demo, sin ninguna marca del neurólogo. Si ninguna alarma toca la crisis, no hay clip.
    detector_max  (⚠️ añadida después de mirar F04.07) de esa misma alarma, el clip con la nota MÁS ALTA del detector:
               si la alarma empezó antes de la crisis (pasa mucho con las ausencias), el clip más "de crisis" suele ser
               otro. Tampoco usa ninguna marca del neurólogo.
Al pasar de neurologo a rejilla se ve cuánto pesa "clip sin alinear y sin recortar"; de rejilla a detector, cuánto pesa
"el detector elige cuándo".
"""

import numpy as np
import pandas as pd

from tfm_comun.clasificacion.parametros import VERSIONES_CLIP

COLUMNAS_VERSION = ['crisis_id', 'version', 'origen_clips', 'ruta_clips', 'fila', 'clip_desde_s', 'segundos_validos',
                    'relleno', 'segundos_crisis_en_clip', 'desfase_s', 'retraso_aviso_s']


def _solape(desde, hasta, inicio, fin):
    return float(max(0.0, min(hasta, fin) - max(desde, inicio)))


def _fila_continuo(clip, crisis, version, retraso=np.nan):
    """Una fila de la tabla de versiones a partir de un clip del continuo."""
    desde, segundos = float(clip.clip_desde_s), float(clip.segundos_validos)
    return {'crisis_id': crisis.crisis_id, 'version': version, 'origen_clips': 'continuo', 'ruta_clips': clip.ruta_clips,
            'fila': int(clip.fila), 'clip_desde_s': desde, 'segundos_validos': segundos, 'relleno': segundos < 12,
            'segundos_crisis_en_clip': _solape(desde, desde + segundos, crisis.inicio_s, crisis.fin_s),
            'desfase_s': desde - float(crisis.inicio_s), 'retraso_aviso_s': retraso}


def clip_rejilla(clips_fichero, crisis):
    """El clip del continuo donde cae el inicio de la crisis (o, si el inicio cae antes del primer clip, el primero que la
    toca). clips_fichero: los clips de su fichero, ordenados."""
    desde = clips_fichero.clip_desde_s.to_numpy(float)
    hasta = desde + clips_fichero.segundos_validos.to_numpy(float)
    dentro = np.flatnonzero((desde <= crisis.inicio_s) & (crisis.inicio_s < hasta))
    if len(dentro) == 0:
        dentro = np.flatnonzero((desde < crisis.fin_s) & (hasta > crisis.inicio_s))
    return None if len(dentro) == 0 else clips_fichero.iloc[dentro[0]]


def clip_detector(clips_fichero, alarmas_fichero, crisis, con_mas_nota=False):
    """El clip de la primera alarma que toca la crisis y el retraso del aviso (o (None, nan)).

    con_mas_nota: False = el clip con el que EMPIEZA la alarma; True = el clip de la alarma con la nota más alta del
    detector (columna nota_detector; empate -> el primero).
    """
    tocan = alarmas_fichero[(alarmas_fichero.inicio_s < crisis.fin_s) & (alarmas_fichero.fin_s > crisis.inicio_s)]
    if tocan.empty:
        return None, np.nan
    primera = tocan.sort_values('inicio_s').iloc[0]
    desde = clips_fichero.clip_desde_s.to_numpy(float)
    if con_mas_nota:
        dentro = clips_fichero[(desde >= float(primera.inicio_s) - 1e-6) & (desde < float(primera.fin_s) - 1e-6)]
        assert len(dentro), f'La alarma de {crisis.crisis_id} no tiene clips.'
        clip = dentro.iloc[[int(np.argmax(dentro.nota_detector.to_numpy(float)))]]
    else:
        clip = clips_fichero[np.isclose(desde, float(primera.inicio_s))]
    assert len(clip) == 1, f'No encuentro el clip de la alarma de {crisis.crisis_id} ({primera.inicio_s} s).'
    return clip.iloc[0], float(primera.aviso_s - crisis.inicio_s)


def tres_versiones(crisis_clasificacion, detector):
    """Una fila por crisis y versión (neurologo, rejilla, detector, detector_max) con el clip que le toca.

    Parámetros:
        crisis_clasificacion: las crisis de una partición (filas de crisis_clasificacion_tusz.csv, F04.01).
        detector: detector_oficial.alarmas_oficiales() de la misma partición (clips, crisis y alarmas del continuo).
    Devuelve: DataFrame con COLUMNAS_VERSION. origen_clips dice de qué carpeta leer el clip: 'f0205' (clips de la Fase 2)
        o 'continuo' (clips del examen en continuo). Las crisis que el detector no ve no tienen filas del detector.
    """
    anotadas = detector['crisis'].set_index('crisis_id')
    faltan = sorted(set(crisis_clasificacion.crisis_id) - set(anotadas.index))
    assert not faltan, f'{len(faltan)} crisis no están en el continuo de la Fase 3 (p. ej. {faltan[:3]}).'
    clips_de = dict(tuple(detector['clips'].groupby('file')))
    alarmas_de = dict(tuple(detector['alarmas'].groupby('file')))
    vacio = detector['alarmas'].iloc[:0]
    filas = []
    for c in crisis_clasificacion.itertuples(index=False):
        anotada = anotadas.loc[c.crisis_id]
        crisis = pd.Series({'crisis_id': c.crisis_id, 'inicio_s': float(anotada.inicio_s), 'fin_s': float(anotada.fin_s)})
        # 1) La del neurólogo: el clip de F04.01 tal cual
        filas.append({'crisis_id': c.crisis_id, 'version': 'neurologo', 'origen_clips': 'f0205', 'ruta_clips': c.ruta_clips,
                      'fila': int(c.fila), 'clip_desde_s': float(anotada.inicio_s), 'segundos_validos': float(c.segundos_validos),
                      'relleno': bool(c.relleno), 'segundos_crisis_en_clip': float(min(c.segundos_validos, c.duracion_s)),
                      'desfase_s': 0.0, 'retraso_aviso_s': np.nan})
        clips_fichero = clips_de.get(c.file)
        if clips_fichero is None:
            continue
        # 2) La de la rejilla del continuo
        rejilla = clip_rejilla(clips_fichero, crisis)
        if rejilla is not None:
            filas.append(_fila_continuo(rejilla, crisis, 'rejilla'))
        # 3) Las del detector: el primer clip de la alarma y el de más nota
        for version, con_mas_nota in (('detector', False), ('detector_max', True)):
            clip, retraso = clip_detector(clips_fichero, alarmas_de.get(c.file, vacio), crisis, con_mas_nota)
            if clip is not None:
                filas.append(_fila_continuo(clip, crisis, version, retraso))
    tabla = pd.DataFrame(filas, columns=COLUMNAS_VERSION)
    assert set(tabla.version) <= set(VERSIONES_CLIP)
    return tabla


def filas_para_puntuar(crisis_clasificacion, versiones, version):
    """Las filas de una versión con todo lo que piden modelos_pliegue.puntuar() (pliegue, clase, segundos, relleno...)."""
    v = versiones[versiones.version == version].drop(columns=['version'])
    datos = crisis_clasificacion.drop(columns=['ruta_clips', 'fila', 'segundos_validos', 'relleno', 'clip_desde_s'],
                                      errors='ignore')
    return datos.merge(v, on='crisis_id', how='inner').reset_index(drop=True)


def cargar_clips_version(filas, rutas):
    """Los clips (log-FFT) de unas filas que pueden venir de dos carpetas, en el orden de las filas.

    rutas: {'f0205': carpeta clips/ de F02.05, 'continuo': carpeta clips/ del examen en continuo (F03.06)}.
    """
    from tfm_comun.red.clips.carga import cargar_lfft
    filas = filas.reset_index(drop=True)
    salida = None
    for origen, ruta in rutas.items():
        sel = (filas.origen_clips == origen).to_numpy()
        if not sel.any():
            continue
        lfft = cargar_lfft(filas[sel], ruta)
        if salida is None:
            salida = np.full((len(filas), *lfft.shape[1:]), np.nan, dtype=np.float16)
        salida[sel] = lfft
    assert salida is not None and filas.origen_clips.isin(list(rutas)).all(), 'Hay filas de una carpeta desconocida.'
    return salida
