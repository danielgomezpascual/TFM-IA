"""
¿Mejora de verdad? La AUC de cada crisis, la media por niño y la comparación niño a niño.

Motivo para cambiar: que cambie cómo se compara o cuándo se acepta un modelo.

Aquí cada crisis tiene su propia calma, así que la AUC se calcula crisis a crisis y luego se hace la media de cada niño. Todos los niños pesan igual.
"""

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from tfm_comun.prediccion.contexto_largo.juzgar import auc_por_ronda
from tfm_comun.prediccion.justo import parametros as P


def por_nino(notas, rondas=None):
    """La AUC media de cada niño. rondas: opcional, un índice (patient, ronda) para quedarse solo con esas crisis."""
    a = auc_por_ronda(notas)
    a.index = a.index.set_names(['patient', 'ronda'])
    return (a if rondas is None else a[a.index.isin(rondas)]).groupby('patient').mean()


def intervalo(valores, semilla=42):
    """El 95 % central de la media, remuestreando niños."""
    v = np.asarray(valores, float)
    medias = v[np.random.default_rng(semilla).integers(0, len(v), (P.VECES_REMUESTREO, len(v)))].mean(axis=1)
    return tuple(float(x) for x in np.percentile(medias, [2.5, 97.5]))


def frente_a(auc, otra):
    """Un modelo frente a otro con los mismos niños: diferencia media, su intervalo, en cuántos gana y Wilcoxon."""
    d = (auc - otra.reindex(auc.index)).dropna()
    bajo, alto = intervalo(d)
    return {'diferencia': float(d.mean()), 'desde': bajo, 'hasta': alto, 'gana en': int((d > 1e-9).sum()), 'pierde en': int((d < -1e-9).sum()),
            'p': float(wilcoxon(d).pvalue) if (d.abs() > 1e-9).sum() >= 5 else float('nan')}


def comparar(aucs, candidatos):
    """Una fila por candidato: frente a X, frente a los dos controles y el veredicto.

    ✅ se acepta: sube SUBIDA_AUC o más, p corregida < ALFA y gana a los dos controles (p < ALFA).
    🟡 promete, sin demostrar: sube SUBIDA_AUC o más, pero falla algo de lo demás.  ❌ no mejora: sube menos.
    """
    filas = {}
    for m in candidatos:
        f = frente_a(aucs[m], aucs[P.BASE])
        f['p corregida'] = min(1.0, f['p'] * len(candidatos)) if pd.notna(f['p']) else float('nan')
        gana = True
        for c in P.CONTROLES:
            k = frente_a(aucs[m], aucs[c])
            f[f'sobre {c}'], f[f'p sobre {c}'] = k['diferencia'], k['p']
            gana &= bool(k['diferencia'] > 0 and k['p'] < P.ALFA)
        sube = f['diferencia'] >= P.SUBIDA_AUC
        f['gana a los controles'] = gana
        f['veredicto'] = ('✅ se acepta' if sube and gana and f['p corregida'] < P.ALFA else '🟡 promete, sin demostrar' if sube else '❌ no mejora')
        filas[m] = f
    return pd.DataFrame(filas).T
