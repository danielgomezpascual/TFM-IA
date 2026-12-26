"""El mapa del modelo frente a los canales que marcó TUSZ (F06.01.TUSZ y F06.02.TUSZ).

Motivo para cambiar: que cambie cómo se mide si el modelo mira donde está la crisis.

    acierta_canales()  -> 0,5 = al azar; 1 = los canales marcados son justo los que más pesan. Solo si hay canales con marca y sin ella.
    como_tang()        -> cobertura (qué parte de lo marcado mira) y precisión (qué parte de lo que mira está marcado), Tang 2022.
    separa()           -> si una cifra distingue dos grupos de pacientes (AUC), con su intervalo.
    con_intervalo()    -> la media por paciente y entre qué valores saldría con otros pacientes parecidos (95 %).
"""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from tfm_comun.explicabilidad import parametros as P


def acierta_canales(importancia, marcados):
    """AUC de los 16 canales. importancia: (16,). marcados: (16,) True / False. NaN si están marcados todos o ninguno."""
    marcados = np.asarray(marcados, bool)
    return float(roc_auc_score(marcados, importancia)) if 0 < marcados.sum() < len(marcados) else np.nan


def como_tang(mapa, marcas):
    """(cobertura, precisión). mapa: (canales, segundos), lo que baja la nota. marcas: igual, True / False."""
    marcas, positivo = np.asarray(marcas, bool), np.clip(mapa, 0, None)
    if not marcas.any() or positivo.max() <= 0:
        return np.nan, np.nan
    mira = positivo / positivo.max() >= P.UMBRAL_TANG
    return float((mira & marcas).sum() / marcas.sum()), float((mira & marcas).sum() / mira.sum())


def con_intervalo(valores, pacientes, veces=P.VECES_INTERVALO, semilla=P.SEMILLA):
    """(media por paciente, desde, hasta, cuántos pacientes). Cada paciente pesa lo mismo, tenga las crisis que tenga."""
    m = pd.Series(np.asarray(valores, float)).groupby(np.asarray(pacientes)).mean().dropna().to_numpy()
    if len(m) < P.MIN_PACIENTES:                                       # muy pocos: la media, sin intervalo
        return float(m.mean()) if len(m) else np.nan, np.nan, np.nan, len(m)
    sorteos = m[np.random.default_rng(semilla).integers(0, len(m), (veces, len(m)))].mean(axis=1)
    return float(m.mean()), *(float(q) for q in np.quantile(sorteos, [.025, .975])), len(m)


def separa(es, valor, veces=P.VECES_INTERVALO, semilla=P.SEMILLA):
    """(AUC, desde, hasta, cuántos pacientes): si el valor es más alto en los que son. Una fila por paciente. 0,5 es tirar una moneda."""
    es, valor = np.asarray(es, bool), np.asarray(valor, float)
    si, no = np.flatnonzero(es), np.flatnonzero(~es)
    if min(len(si), len(no)) < P.MIN_PACIENTES:
        return (float(roc_auc_score(es, valor)) if len(si) and len(no) else np.nan), np.nan, np.nan, len(es)
    rng = np.random.default_rng(semilla)
    sorteos = [roc_auc_score(es[i], valor[i]) for i in (np.r_[rng.choice(si, len(si)), rng.choice(no, len(no))] for _ in range(veces))]
    return float(roc_auc_score(es, valor)), *(float(q) for q in np.quantile(sorteos, [.025, .975])), len(es)
