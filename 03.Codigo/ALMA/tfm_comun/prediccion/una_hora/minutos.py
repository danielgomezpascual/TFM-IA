"""
Qué minutos grabados son calma, y dónde están los ⏳.

Motivo para cambiar: que cambie qué se considera calma.

La calma guardada en F02.05 está a 2 h o más de cualquier crisis. Aquí se recorren los horarios de todos los EDF, minuto a minuto, y se apunta a
cuánto está cada uno de la crisis anterior y de la siguiente. Los ⏳ son los de siempre: no cambian.
"""

import numpy as np
import pandas as pd

from tfm_comun.prediccion.una_hora import parametros as P
from tfm_comun.pruebas_entrada.inicio_clips import inicio_clip_edf

COLUMNAS = ['patient', 'ronda', 'clase', 'crisis_id', 'file', 'id_tramo', 'id_clip', 'inicio_edf_s', 'segundos_validos', 't_inicio_s', 'desde_s',
            'clip_desde_s', 't_fin_s', 't_s', 'horas_anterior', 'horas_siguiente']


def _distancias(t, crisis):
    """Horas desde el final de la crisis anterior y hasta el inicio de la siguiente (inf si no hay). Un minuto que toca una crisis da 0."""
    ini, fin = np.sort(crisis.t_inicio_s.to_numpy(float)), np.sort(crisis.t_fin_s.to_numpy(float))
    con_inf = lambda x, extremo: np.concatenate([x, [extremo]])
    antes = np.searchsorted(ini, t + P.MINUTO_S, side='left') - 1                       # última crisis que ya ha empezado al acabar el minuto
    anterior = np.where(antes >= 0, t - fin[np.maximum(antes, 0)], np.inf) if len(fin) else np.full(len(t), np.inf)
    siguiente = con_inf(ini, np.inf)[antes + 1] - (t + P.MINUTO_S)
    return np.maximum(anterior, 0) / 3600, np.maximum(siguiente, 0) / 3600


def minutos_de_calma(edfs, crisis, horas):
    """Una fila por minuto completo grabado a `horas` o más de cualquier crisis. Los seguidos de un mismo EDF forman un tramo."""
    partes = []
    for f in edfs.itertuples():
        dentro = P.MINUTO_S * np.arange(int(f.duracion_s // P.MINUTO_S), dtype=float)
        t = f.t_inicio_s + dentro
        ant, sig = _distancias(t, crisis[crisis.patient == f.patient])
        vale = np.flatnonzero((ant >= horas) & (sig >= horas))
        if not len(vale):
            continue
        tramo = np.concatenate([[0], np.cumsum(np.diff(vale) > 1)])
        m = pd.DataFrame({'t_s': t[vale], 'inicio_edf_s': dentro[vale], 'horas_anterior': ant[vale], 'horas_siguiente': sig[vale], 'tramo': tramo})
        m['t_inicio_s'] = m.groupby('tramo').t_s.transform('min')
        m['t_fin_s'] = m.groupby('tramo').t_s.transform('max') + P.MINUTO_S
        inicio = m.groupby('tramo').inicio_edf_s.transform('min').astype(int).astype(str)
        partes.append(m.assign(patient=f.patient, file=f.file, id_tramo=f'{f.file}_calma_' + inicio, id_clip=f'{f.file}_calma_min_' + m.inicio_edf_s.astype(int).astype(str),
                               clip_desde_s=m.t_s - m.t_inicio_s))
    c = pd.concat(partes, ignore_index=True)
    return c.assign(ronda=-1, clase='interictal', crisis_id=None, segundos_validos=float(P.MINUTO_S), desde_s=0.0)[COLUMNAS]


def avisos(examen, crisis):
    """Los ⏳ del examen de siempre (F02.06.CHB), con las mismas columnas. examen: con 't_s'."""
    a = examen[examen.clase == 'preictal'].drop_duplicates('id_clip').copy()
    a['inicio_edf_s'] = inicio_clip_edf(a)
    a[['horas_anterior', 'horas_siguiente']] = np.nan
    for nino, g in a.groupby('patient'):
        a.loc[g.index, 'horas_anterior'], a.loc[g.index, 'horas_siguiente'] = _distancias(g.t_s.to_numpy(float), crisis[crisis.patient == nino])
    return a[COLUMNAS].reset_index(drop=True)
