"""Qué clips caen en cada trozo de un reparto (particiones_<corpus>.csv de F02.03 o un control de F02.04.TUSZ).

Motivo para cambiar: que cambie la regla para decidir si un clip pertenece a un trozo.

Regla: un clip va a un trozo si TODA su señal real (de desde_s a desde_s + segundos_validos) cae dentro del trozo.
Así un clip nunca mezcla dos trozos (por ejemplo, uno de estudio y otro de examen): no hay fugas.
Un mismo clip puede salir en varias filas (p. ej. en 🧒 CHB-MIT, en el estudio de una ronda y en el examen de otra):
se guarda una sola vez en disco y aquí solo se apunta.
"""

import numpy as np
import pandas as pd

from tfm_comun.adaptador.cortes import TOLERANCIA_S

COLUMNAS_CLIP = ['id_clip', 'ruta_clips', 'fila', 'clip_desde_s', 'segundos_validos', 'relleno', 'pico_uv',
                 'encima_umbral', 'plano', 'segundos_crisis', 'dudoso']


def repartir(trozos, clips):
    """Una fila por (trozo, clip): las columnas del trozo + las del clip (COLUMNAS_CLIP).

    Parámetros:
        trozos: tabla con 'id_tramo', 'desde_s' y 'hasta_s' (particiones_<corpus>.csv o un control).
        clips: clips_<corpus>.csv (una fila por clip, con 'id_tramo', 'desde_s' y 'segundos_validos').
    Devuelve:
        DataFrame. Los trozos sin ningún clip no salen (se cuentan aparte con trozos_sin_clips()).
    """
    c = clips.rename(columns={'desde_s': 'clip_desde_s'}).reindex(columns=['id_tramo', *COLUMNAS_CLIP])
    # Al cruzar, segundos_crisis del clip pisa la del trozo (la de particiones es la del tramo entero)
    trozos = trozos.drop(columns=[x for x in ['segundos_crisis'] if x in trozos])
    t = trozos.reset_index(drop=True).assign(_fila_trozo=lambda d: d.index)
    unidos = t.merge(c, on='id_tramo', how='inner')
    dentro = ((unidos.clip_desde_s >= unidos.desde_s - TOLERANCIA_S)
              & (unidos.clip_desde_s + unidos.segundos_validos <= unidos.hasta_s + TOLERANCIA_S))
    return unidos[dentro].sort_values(['_fila_trozo', 'clip_desde_s']).reset_index(drop=True)


def trozos_sin_clips(trozos, repartido):
    """Los trozos que se quedan sin ningún clip (demasiado cortos, o pegados al arranque del filtro)."""
    t = trozos.reset_index(drop=True)
    return t[~t.index.isin(repartido._fila_trozo.unique())]


def cobertura(trozos, repartido):
    """Qué parte de los segundos de los trozos queda dentro de algún clip (1 = todo). Se pierde algo en los bordes.

    Con clips solapados (⚡ de 🏥 TUSZ) cada segundo se cuenta una sola vez, aunque esté en varios clips.
    """
    total = float(trozos.duracion_s.sum()) if 'duracion_s' in trozos else float((trozos.hasta_s - trozos.desde_s).sum())
    if not total or repartido.empty:
        return 0.0
    # El trozo de cada fila: '_fila_trozo' (al salir de repartir) o 'fila_particiones' (ya renombrada en el notebook)
    clave = next((c for c in ['_fila_trozo', 'fila_particiones'] if c in repartido), None)
    r = repartido.assign(_trozo=repartido[clave] if clave else
                         repartido.groupby(['id_tramo', 'desde_s', 'hasta_s']).ngroup())
    r = r.sort_values(['_trozo', 'clip_desde_s'])
    inicio = r.clip_desde_s.to_numpy(dtype=float)
    fin = inicio + r.segundos_validos.to_numpy(dtype=float)
    # Hasta dónde llegaban los clips anteriores del mismo trozo: lo que pase de ahí es nuevo
    hasta_antes = (r.assign(_fin=fin).groupby('_trozo')._fin.cummax().groupby(r._trozo.to_numpy()).shift()
                   .fillna(-np.inf).to_numpy())
    nuevo = np.clip(fin - np.maximum(inicio, hasta_antes), 0, None)
    return float(nuevo.sum()) / total
