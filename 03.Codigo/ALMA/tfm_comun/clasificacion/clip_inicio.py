"""Elegir el clip del INICIO de cada crisis cuando el tramo lleva EEG de antes y de después (F05.01.TUSZ).

Motivo para cambiar: que cambie qué clip representa el inicio de una crisis.

Desde el 2026-12-11 (F02.01.TUSZ) cada tramo ⚡ guarda hasta 12 s de EEG antes y después de la crisis, y se corta un clip
cada 2 s. El primer clip del tramo ya no es el inicio de la crisis: es casi todo EEG de antes. Como una película con
anuncios delante: hay que saltarse los anuncios. Dónde empieza la crisis lo dice la columna crisis_desde_s.

Regla: el clip que empieza MÁS CERCA del inicio de la crisis; si hay empate, el que empieza antes. Se considera que se ve
el inicio si el clip no empieza más de MAX_RETRASO_S después. Si empieza antes no pasa nada: el inicio está dentro.
"""

import pandas as pd

from tfm_comun.clasificacion.crisis import COLUMNAS_CRISIS

MAX_RETRASO_S = 1.0        # la mitad del salto entre clips (2 s): siempre hay un clip así de cerca si se ve el inicio
TOLERANCIA_S = 1e-6

COLUMNAS_CONTEXTO = COLUMNAS_CRISIS + ['segundos_crisis', 'desfase_s', 'inicio_crisis_edf_s']


def con_desfase(clips):
    """Añade desfase_s: cuándo empieza el clip respecto a la crisis (0 = a la vez, 3 = 3 s después, -2 = 2 s antes)."""
    return clips.assign(desfase_s=(clips.clip_desde_s - clips.crisis_desde_s).round(3))


def clip_del_inicio(clips):
    """Una fila por crisis: el clip más cercano a su inicio.

    Parámetros:
        clips: los clips ⚡ de crisis.clips_ictales().
    Columnas que cambian respecto al reparto:
        duracion_s: lo que dura la CRISIS (en el reparto es lo que dura el tramo, con el EEG de alrededor).
        inicio_visto: si el clip contiene el inicio de la crisis.
        inicio_crisis_edf_s: segundo del EDF en que empieza la crisis. Usar esto y no el nombre del clip (id_clip).
    """
    candidatos = con_desfase(clips)
    candidatos['distancia_s'] = candidatos.desfase_s.abs()
    candidatos = candidatos.sort_values(['crisis_id', 'distancia_s', 'clip_desde_s'])
    una = candidatos.drop_duplicates('crisis_id', keep='first').copy()
    una['n_clips'] = una.crisis_id.map(clips.groupby('crisis_id').size())
    una['inicio_visto'] = una.desfase_s <= MAX_RETRASO_S + TOLERANCIA_S
    una['duracion_s'] = (una.crisis_hasta_s - una.crisis_desde_s).round(2)
    una['inicio_crisis_edf_s'] = (una.inicio_s + una.crisis_desde_s).round(3)
    return una[COLUMNAS_CONTEXTO].reset_index(drop=True)


def crisis_dentro_del_clip(crisis, orden):
    """Por clase: cuánto duran las crisis y cuántos segundos de crisis lleva el clip elegido."""
    g = crisis.groupby('clase_tang')
    tabla = pd.DataFrame({
        'crisis': g.size(),
        'duración p25 (s)': g.duracion_s.quantile(0.25),
        'duración mediana (s)': g.duracion_s.median(),
        'duración p75 (s)': g.duracion_s.quantile(0.75),
        'crisis en el clip, mediana (s)': g.segundos_crisis.median(),
        'clips con EEG de alrededor': (crisis.segundos_crisis < crisis.segundos_validos - 0.5).groupby(crisis.clase_tang).sum(),
        'clips con relleno': crisis.relleno.astype(bool).groupby(crisis.clase_tang).sum(),
    })
    tabla['% con EEG de alrededor'] = 100 * tabla['clips con EEG de alrededor'] / tabla.crisis
    return tabla.reindex(orden)
