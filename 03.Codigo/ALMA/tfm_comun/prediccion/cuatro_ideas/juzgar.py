"""
Las comparaciones y el veredicto de cada idea.

Motivo para cambiar: que cambie cuándo se acepta una idea.
"""

import numpy as np
import pandas as pd

from tfm_comun.prediccion.cuatro_ideas import parametros as P
from tfm_comun.prediccion.justo.juzgar import frente_a


def juzgar(auc):
    """Una fila por idea: cuánto sube frente a la GRU, si gana a los controles y el veredicto. auc: {modelo: AUC por persona}."""
    filas = {}
    for idea, m in P.IDEAS.items():
        f = frente_a(auc[m], auc['G'])
        f['p corregida'] = min(1.0, f['p'] * P.COMPARACIONES) if pd.notna(f['p']) else np.nan
        f['sube'] = bool(f['diferencia'] >= P.SUBIDA_AUC)
        f['demostrado'] = bool(f['sube'] and f['p corregida'] < P.ALFA)
        controles = [frente_a(auc[m], auc[c]) for c in P.CONTROLES]
        f['gana a los controles'] = bool(all(c['diferencia'] > 0 and c['p'] < P.ALFA for c in controles))
        f['veredicto'] = '🟡 candidata' if f['demostrado'] and f['gana a los controles'] else '⚪ pista, sin demostrar' if f['sube'] else '❌ no mejora'
        filas[idea] = f
    return pd.DataFrame(filas).T.rename_axis('idea')


def suerte_de_la_mejor(auc, veces=20000, semilla=0):
    """Si ninguna idea sirviera, ¿con qué frecuencia la mejor de las cuatro subiría tanto como la mejor de aquí?

    Se cambia al azar el signo de lo que gana o pierde cada persona (el mismo para las cuatro ideas) y se mira la mejor media cada vez.
    """
    d = np.stack([(auc[m] - auc['G']).to_numpy(float) for m in P.IDEAS.values()])          # (ideas, personas)
    signos = np.random.default_rng(semilla).choice([-1.0, 1.0], (veces, d.shape[1]))
    return float((((signos @ d.T) / d.shape[1]).max(axis=1) >= d.mean(axis=1).max() - 1e-12).mean())
