"""Una fila por crisis para clasificar: su clase y el clip con el que se clasifica.

Motivo para cambiar: que cambie qué clip representa a cada crisis o qué crisis entran.

Como Tang et al. (2022), cada crisis se clasifica con su PRIMER clip de 12 s: el que empieza en el inicio
de la crisis, que es donde más se parece a como empezó. Las crisis que ya habían empezado cuando arranca
la parte útil del fichero (se descartan los primeros segundos, F02.03.TUSZ) no tienen su inicio: se marcan
con inicio_visto = False.
"""

import numpy as np
import pandas as pd

from tfm_comun.clasificacion.parametros import CLASE_TANG_DE_TIPO, TIPOS_ANEXO, TIPOS_FUERA

COLUMNAS_CRISIS = ['crisis_id', 'split', 'patient', 'session', 'file', 'tipo', 'grupo', 'clase_tang', 'tipo_anexo',
                   'pliegue', 'inicio_visto', 'n_clips', 'duracion_s', 'id_clip', 'ruta_clips', 'fila', 'clip_desde_s',
                   'segundos_validos', 'relleno']


def clips_ictales(reparto):
    """Los clips ⚡ ictal que se pueden usar (usar y no planos), con su clase de Tang y sin los tipos de fuera."""
    clips = reparto[(reparto.clase == 'ictal') & reparto.usar & ~reparto.plano]
    clips = clips[~clips.tipo.isin(TIPOS_FUERA)].copy()
    clips['clase_tang'] = clips.tipo.map(CLASE_TANG_DE_TIPO)
    clips['tipo_anexo'] = clips.tipo.where(clips.tipo.isin(TIPOS_ANEXO))
    return clips.sort_values(['crisis_id', 'clip_desde_s']).reset_index(drop=True)


def una_fila_por_crisis(clips):
    """El primer clip de cada crisis, con cuántos clips tiene y si se ve su inicio."""
    n_clips = clips.groupby('crisis_id').size()
    primera = clips.drop_duplicates('crisis_id', keep='first').copy()
    primera['n_clips'] = primera.crisis_id.map(n_clips)
    primera['inicio_visto'] = np.isclose(primera.clip_desde_s, 0) & np.isclose(primera.desde_s, 0)
    return primera[COLUMNAS_CRISIS].reset_index(drop=True)


def perdidas_inicio(crisis):
    """Tabla: por clase y partición, crisis con el inicio visto, sin él y qué parte se pierde si se quitan."""
    tabla = pd.crosstab([crisis.clase_tang, crisis.split], crisis.inicio_visto).reindex(columns=[True, False], fill_value=0)
    tabla.columns = ['con inicio', 'sin inicio']
    tabla['% que se pierde'] = 100 * tabla['sin inicio'] / tabla.sum(axis=1)
    return tabla
