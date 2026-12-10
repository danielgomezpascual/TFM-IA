"""
COMPARAR MODELOS niño a niño (F03.10.CHB): pruebas por parejas, corrección de Bonferroni e intervalos por remuestreo.

Motivo para cambiar: que cambie la prueba, el número de remuestreos o qué comparaciones se fijan de antemano.

Por qué así:
- La unidad es el NIÑO (20): cada niño da una AUC por modelo, y las AUC de dos modelos en el mismo niño van
  emparejadas. Se usa la prueba de Wilcoxon de rangos con signo (no supone forma de la distribución).
- Al hacer varias comparaciones, alguna saldría "significativa" por casualidad. Bonferroni: cada una se juzga con
  alfa / número de comparaciones.
- El intervalo de la AUC mediana sale de remuestrear niños (bootstrap): dice cuánto podría moverse con otros 20.
"""

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from tfm_comun.prediccion.azar_prediccion import ALFA

REMUESTREOS = 2000
SEMILLA = 0


def intervalo_mediana(valores, remuestreos=REMUESTREOS, semilla=SEMILLA, nivel=0.95):
    """(mediana, inferior, superior) de la mediana, remuestreando niños con reemplazo."""
    v = np.asarray(pd.Series(valores).dropna(), dtype=float)
    g = np.random.default_rng(semilla)
    medianas = np.median(g.choice(v, size=(remuestreos, len(v)), replace=True), axis=1)
    cola = (1 - nivel) / 2
    return float(np.median(v)), float(np.quantile(medianas, cola)), float(np.quantile(medianas, 1 - cola))


def comparar_parejas(auc, parejas, alfa=ALFA):
    """Una fila por pareja (a, b): niños, en cuántos gana cada uno, diferencia mediana, p de Wilcoxon y Bonferroni.

    auc: DataFrame niños × modelos. parejas: lista de (modelo_a, modelo_b), fijada ANTES de mirar.
    """
    filas = []
    for a, b in parejas:
        d = auc[[a, b]].dropna()
        dif = d[a] - d[b]
        p = float(wilcoxon(d[a], d[b], zero_method='zsplit').pvalue) if (dif != 0).any() else 1.0
        filas.append({'modelo': a, 'frente a': b, 'niños': len(d), 'gana': int((dif > 0).sum()), 'pierde': int((dif < 0).sum()),
                      'dif_mediana_auc': float(dif.median()), 'p': p})
    t = pd.DataFrame(filas)
    t['p_bonferroni'] = np.minimum(1.0, t.p * len(t))
    t['conclusión'] = np.where(t.p_bonferroni < alfa, np.where(t.dif_mediana_auc > 0, '🟢 mejor', '🔴 peor'), '⚪ sin diferencia clara')
    return t
