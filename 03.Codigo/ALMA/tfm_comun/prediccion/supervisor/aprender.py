"""
El supervisor aprende con los avisos de OTROS niños.

Motivo para cambiar: que cambie el modelo, con quién aprende o cuánto pesa cada niño.

Es una regresión logística: una suma con pesos. Con 19 niños no hay para algo más grande, y así se ve en qué se fija.
Los avisos de los otros niños son de crisis que su GRU no había estudiado (F03.21.CHB): si no, sus notas serían demasiado buenas.
"""

from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from tfm_comun.prediccion.cg_mambanet.parametros import MISMA_PERSONA
from tfm_comun.prediccion.supervisor import parametros as P


def persona(ninos):
    """chb01 y chb21 son la misma niña: cuentan como una."""
    return ninos.replace(MISMA_PERSONA)


def para_estudiar(avisos):
    """Los avisos con los que se puede aprender: minutos enteros y sin la calma de 1-2 h antes de una crisis."""
    temprano = (avisos.clase != 'preictal') & (avisos.horas_siguiente < P.CERCA_H)
    return avisos[(avisos.segundos >= P.SEGUNDOS_MINIMOS) & ~temprano]


def pesos(estudio):
    """Cada persona suma 1 en cada clase, y las dos clases suman lo mismo."""
    quien, clase = persona(estudio.patient), estudio.clase == 'preictal'
    w = 1 / estudio.groupby([quien, clase]).id_clip.transform('size')
    por_clase = w.groupby(clase).transform('sum')
    return w * w.sum() / 2 / por_clase


def entrenar(estudio, medidas):
    modelo = make_pipeline(StandardScaler(), LogisticRegression(C=P.C, max_iter=2000))
    return modelo.fit(estudio[medidas].to_numpy(float), (estudio.clase == 'preictal').to_numpy(int), logisticregression__sample_weight=pesos(estudio).to_numpy())


def puntuar(modelo, avisos, medidas):
    """De 0 (parece falsa alarma) a 1 (parece un aviso bueno)."""
    return modelo.predict_proba(avisos[medidas].to_numpy(float))[:, 1]


def sin_ver_al_nino(avisos, medidas, progreso=None):
    """Los puntos de cada aviso, dados por un supervisor que no conoce a ese niño.

    Devuelve (puntos, para_elegir):
        puntos: Serie, un valor por aviso. Es lo que se examina.
        para_elegir: {persona k: Serie}. Los puntos de los DEMÁS niños dados por supervisores que no conocen ni a ese niño ni a k.
                     Con ellos se elige el listón de k sin que k haya participado en nada.
    """
    quien, estudio = persona(avisos.patient).to_numpy(), para_estudiar(avisos)
    quien_estudio = persona(estudio.patient).to_numpy()
    personas = sorted(set(quien))
    puntos = np.full(len(avisos), np.nan)
    para_elegir = {k: np.full(len(avisos), np.nan) for k in personas}

    # 1) Los que se examinan: el supervisor no conoce al niño
    for k in personas:
        suyos = quien == k
        puntos[suyos] = puntuar(entrenar(estudio[quien_estudio != k], medidas), avisos[suyos], medidas)

    # 2) Los que sirven para elegir listones: no conoce a ninguno de los dos de la pareja
    parejas = list(combinations(personas, 2))
    for a, b in (parejas if progreso is None else progreso(parejas, desc='supervisores', leave=False)):
        modelo = entrenar(estudio[(quien_estudio != a) & (quien_estudio != b)], medidas)
        para_elegir[a][quien == b] = puntuar(modelo, avisos[quien == b], medidas)
        para_elegir[b][quien == a] = puntuar(modelo, avisos[quien == a], medidas)
    return pd.Series(puntos, index=avisos.index), {k: pd.Series(v, index=avisos.index) for k, v in para_elegir.items()}
