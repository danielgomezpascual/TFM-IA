"""
La regresión logística que hace de filtro: si con ella la sincronía no aporta nada, no merece la pena entrenar una red.

Motivo para cambiar: que cambie el modelo del filtro.
"""

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from tfm_comun.linea_base.por_ronda import COLUMNAS_NOTA, tiempo_clip
from tfm_comun.prediccion.sincronia import parametros as P
from tfm_comun.red.clips.reparto_final import filas_entrenar, filas_examinar


def notas_logistica(reparto, medidas, posicion):
    """Un modelo por crisis: aprende con su estudio y pone nota a su examen. Devuelve las notas, con las columnas de siempre.

    medidas: array (minutos, medidas). posicion: Serie {id_clip: fila de medidas}. Rellenar huecos y poner en escala se aprende SOLO con el estudio.
    """
    partes = []
    for _, r in reparto.groupby(['patient', 'ronda'], sort=False):
        e, x = filas_entrenar(r), filas_examinar(r)
        modelo = make_pipeline(SimpleImputer(strategy='median', keep_empty_features=True), StandardScaler(), LogisticRegression(C=P.C, max_iter=3000))
        modelo.fit(medidas[posicion.loc[e.id_clip].to_numpy()], (e.clase == 'preictal').to_numpy(int), logisticregression__sample_weight=e.peso.to_numpy())
        nota = modelo.predict_proba(medidas[posicion.loc[x.id_clip].to_numpy()])[:, 1]
        partes.append(x.assign(t_s=tiempo_clip(x), t_fin_tramo_s=x.t_fin_s, nota=nota)[COLUMNAS_NOTA])
    return pd.concat(partes, ignore_index=True)


def juntar(una, otra):
    """La media de dos notas, minuto a minuto."""
    clave = ['patient', 'ronda', 'id_clip']
    segunda = una[clave].merge(otra[[*clave, 'nota']], on=clave, how='left', validate='one_to_one').nota
    return una.assign(nota=(una.nota.to_numpy() + segunda.to_numpy()) / 2)


def frente_a_corregida(frente):
    """Añade la p corregida por las veces que se ha podido acertar, y si llega a lo que se pedía."""
    t = frente.astype(float).copy()
    t['p corregida'] = np.minimum(1, t.p * P.COMPARACIONES)
    t['lo consigue'] = (t.diferencia >= P.SUBIDA_AUC) & (t['p corregida'] < P.ALFA)
    return t
