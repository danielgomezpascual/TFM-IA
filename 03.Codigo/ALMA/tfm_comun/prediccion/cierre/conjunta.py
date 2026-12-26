"""
Las preguntas para todos los niños juntos: ¿avisa más que el azar? ¿gana al modelo tonto niño a niño?

Motivo para cambiar: que cambie cómo se juntan los niños o cómo se comparan dos modelos.

Con 3-10 crisis, la prueba de un solo niño casi nunca puede demostrar nada. Sumando los avisos de todos, sí: es como preguntar si una
moneda está trucada con 5 tiradas o con 66.
"""

import numpy as np
from scipy.stats import wilcoxon


def prueba_conjunta(tabla):
    """¿Se avisan más crisis de las que se avisarían por casualidad, con todos los niños?

    tabla: por niño, con crisis, avisadas y p_azar (la probabilidad de que el modelo suene en 30 min de calma cualesquiera).
    Cada crisis es una tirada con la p_azar de su niño; se calcula la probabilidad exacta de cada número de aciertos.
    """
    t = tabla.dropna(subset=['p_azar'])
    probabilidad = np.ones(1)
    for n, p in zip(t.crisis.astype(int), t.p_azar.astype(float)):
        for _ in range(n):
            probabilidad = np.convolve(probabilidad, [1 - p, p])
    avisadas = int(t.avisadas.sum())
    return {'crisis': int(t.crisis.sum()), 'avisadas': avisadas, 'avisaría el azar': float((t.crisis * t.p_azar).sum()),
            'p conjunta': float(min(1.0, probabilidad[avisadas:].sum())), 'niños sin prueba': int(len(tabla) - len(t))}


def nino_a_nino(auc, auc_otro):
    """Un modelo frente a otro con los mismos niños: en cuántos gana, la diferencia típica y Wilcoxon."""
    d = (auc - auc_otro.reindex(auc.index)).dropna()
    return {'gana en': int((d > 0).sum()), 'pierde en': int((d < 0).sum()), 'diferencia típica': float(d.median()),
            'p': float(wilcoxon(d).pvalue) if (d != 0).sum() >= 5 else float('nan')}
