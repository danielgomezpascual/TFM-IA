"""La fuerza de F02.04 (AUROC llevada a 0,5-1) teniendo en cuenta el peso de cada clip.

Motivo para cambiar: que cambie cómo se mide la fuerza con pesos.

Por qué hace falta: al entrenar con pesos (pesos.py), un clip con peso 0,03 cuenta casi nada. La pregunta
"¿esta pista separa las clases?" hay que hacerla como la verá la red, es decir, con esos mismos pesos.
Es la misma fuerza de prediccion/auditoria/fuerza.py (se duplica a propósito: así aquella sigue siendo sencilla).
"""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def fuerza_ponderada(etiqueta, valores, pesos=None):
    """(auroc, fuerza) de una variable con pesos. Una sola clase o variable constante -> (0,5, 0,5)."""
    etiqueta, valores = np.asarray(etiqueta), np.asarray(valores, dtype=float)
    pesos = np.ones(len(etiqueta)) if pesos is None else np.asarray(pesos, dtype=float)
    vale = pesos > 0
    etiqueta, valores, pesos = etiqueta[vale], valores[vale], pesos[vale]
    if len(np.unique(etiqueta)) < 2 or np.nanstd(valores) == 0:
        return 0.5, 0.5
    auroc = float(roc_auc_score(etiqueta, valores, sample_weight=pesos))
    return auroc, max(auroc, 1 - auroc)


def fuerza_ponderada_dentro(tabla, variable, columna_peso=None, columna_paciente='patient', columna_etiqueta='etiqueta'):
    """Fuerza DENTRO de cada paciente (media de sus AUROC, pesando por el peso total del paciente).

    Un paciente con la variable constante cuenta como 0,5 (dentro de él, no separa).
    Devuelve (auroc_media, fuerza, n_pacientes).
    """
    aurocs, totales = [], []
    for _, p in tabla.groupby(columna_paciente):
        w = p[columna_peso] if columna_peso else None
        if p[columna_etiqueta].nunique() < 2 or (w is not None and (w[p[columna_etiqueta] == 1].sum() == 0
                                                                      or w[p[columna_etiqueta] == 0].sum() == 0)):
            continue
        aurocs.append(fuerza_ponderada(p[columna_etiqueta], p[variable], w)[0])
        totales.append(float(w.sum()) if w is not None else len(p))
    if not aurocs:
        return 0.5, 0.5, 0
    media = float(np.average(aurocs, weights=totales))
    return media, max(media, 1 - media), len(aurocs)


def pista_paciente(tabla, columna_peso=None, columna_etiqueta='etiqueta'):
    """El atajo del paciente: si la red solo supiera QUIÉN es el paciente, ¿cuánto acertaría?

    A cada clip se le da como "pista" la parte de peso de la clase positiva de su paciente (con esos mismos pesos)
    y se mide su fuerza. 0,5 = saber el paciente no ayuda nada; cerca de 1 = el paciente delata la clase.
    """
    w = tabla[columna_peso] if columna_peso else pd.Series(1.0, index=tabla.index)
    positiva = (tabla[columna_etiqueta] * w).groupby(tabla['patient']).sum() / w.groupby(tabla['patient']).sum()
    pista = tabla['patient'].map(positiva.fillna(0.5))
    return fuerza_ponderada(tabla[columna_etiqueta], pista, w)

