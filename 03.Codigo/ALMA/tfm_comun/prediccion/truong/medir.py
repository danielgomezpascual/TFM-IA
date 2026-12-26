"""
Las mismas notas, contadas de tres formas: la del TFM, solo con la calma lejana y la de Truong.

Motivo para cambiar: que cambie cómo se cuentan aciertos y falsas alarmas.

    nuestra       cada minuto tiene una nota; si llega a 0,5, suena (y no se repite en 30 min). Calma a ≥ 2 h de una crisis.
    calma_lejana  lo mismo, contando solo la calma a ≥ 4 h.
    truong        calma a ≥ 4 h, y suena si 8 de las últimas 10 ventanas de 30 s llegan a 0,5.
"""

import numpy as np
import pandas as pd

from tfm_comun.linea_base.por_ronda import COLUMNAS_NOTA
from tfm_comun.prediccion.alarmas import alarmas, resumen_ninos, resumen_rondas
from tfm_comun.prediccion.azar_prediccion import (auc_ninos, comparar_con_azar, prob_aviso_ventanas, techo_auc_azar,
                                                  veredicto_final)
from tfm_comun.prediccion.truong import parametros as P
from tfm_comun.prediccion.umbrales_chbmit import UMBRAL_ALARMA


def horas_a_crisis(clips, crisis):
    """Horas de cada clip a la crisis más cercana, antes o después. clips: patient, t_s, segundos_validos."""
    salida = np.full(len(clips), np.inf)
    for nino, filas in clips.groupby('patient').indices.items():
        c = crisis[crisis.patient == nino]
        inicio = clips.t_s.to_numpy(float)[filas][:, None]
        fin = inicio + clips.segundos_validos.to_numpy(float)[filas][:, None]
        distancia = np.maximum(np.maximum(c.t_inicio_s.to_numpy() - fin, inicio - c.t_fin_s.to_numpy()), 0)
        salida[filas] = distancia.min(axis=1) / 3600
    return salida


def notas_por_clip(examen, notas_ventana):
    """De la nota de cada ventana a la de cada clip (la media de sus dos mitades), con las columnas de siempre.

    examen: filas del examen (reparto) con 't_s'. notas_ventana: patient, ronda, id_clip, mitad, nota.
    """
    media = notas_ventana.groupby(['patient', 'ronda', 'id_clip'], as_index=False).nota.mean()
    x = examen.assign(segundos=examen.segundos_validos, t_fin_tramo_s=examen.t_fin_s).merge(media, on=['patient', 'ronda', 'id_clip'])
    return x[COLUMNAS_NOTA]


def tabla_por_nino(notas):
    """El resultado por niño, como en F03.02.CHB (con la prueba del azar y el veredicto)."""
    por_ronda, _ = resumen_rondas(notas)
    t = comparar_con_azar(resumen_ninos(por_ronda), prob_aviso_ventanas(notas)[0]).join(auc_ninos(notas))
    t['techo_azar'] = techo_auc_azar(notas)[0]
    t['veredicto'] = veredicto_final(t)
    return t.droplevel('esquema')


def _alarma_truong(notas_ventana):
    """Una fila por ronda: ¿avisada?, falsas alarmas y horas de calma con la regla de 8 de 10."""
    filas = []
    for (nino, ronda), g in notas_ventana.groupby(['patient', 'ronda']):
        g = g.drop_duplicates('fin_s').sort_values('fin_s')
        fin = g.fin_s.to_numpy(float)
        pasan = np.concatenate([[0], np.cumsum(g.nota.to_numpy() >= UMBRAL_ALARMA)])
        desde = np.searchsorted(fin, fin - P.VENTANAS_ALARMA * P.VENTANA_S + 1e-3, side='right')
        suena = alarmas(fin, pasan[1:] - pasan[desde], umbral=P.POSITIVAS_ALARMA)
        pre = (g.clase == 'preictal').to_numpy()
        filas.append({'patient': nino, 'ronda': ronda, 'avisada': bool(suena[pre].any()), 'falsas_alarmas': int(suena[~pre].sum()),
                      'horas_inter': (~pre).sum() * P.VENTANA_S / 3600})
    return pd.DataFrame(filas)


def medir(notas_clip, notas_ventana, lejana, forma):
    """Una fila por niño con crisis, avisadas, falsas_alarmas y horas_inter, contando con una de P.MEDIDAS.

    notas_ventana: con 'clase' y 'fin_s'. lejana: Serie {id_clip: True si la calma está a ≥ CALMA_LEJANA_H}.
    """
    sirve = lambda n: n[(n.clase == 'preictal') | n.id_clip.map(lejana).astype(bool)]
    if forma == 'truong':
        por_ronda = _alarma_truong(sirve(notas_ventana))
    else:
        por_ronda, _ = resumen_rondas(notas_clip if forma == 'nuestra' else sirve(notas_clip))
    g = por_ronda.groupby('patient')
    return pd.DataFrame({'crisis': g.size(), 'avisadas': g.avisada.sum().astype(int), 'falsas_alarmas': g.falsas_alarmas.sum(),
                         'horas_inter': g.horas_inter.sum()})


def resumir(tabla):
    """Las cifras de un grupo de niños juntos."""
    return {'niños': len(tabla), 'crisis': int(tabla.crisis.sum()), 'crisis avisadas': tabla.avisadas.sum() / tabla.crisis.sum(),
            'FA/h': tabla.falsas_alarmas.sum() / tabla.horas_inter.sum(), 'horas de calma': tabla.horas_inter.sum()}
