"""Los cuatro grupos de Tang et al. (2022) a partir del sistema de tres: se añade un especialista en tónico-clónicas (F05.20.TUSZ).

Motivo para cambiar: que cambie cómo se separan las tónico-clónicas o cómo se hace la comparación con Tang.

    grupo_de()     el grupo de Tang de cada tipo: CT = tcsz y tnsz, que en el sistema de tres van dentro de las generalizadas
    como_objetivo() los clips, preparados para que especialista_ausencias.py aprenda "¿es CT?" en vez de "¿es AB?"
    cuatro()       primero el especialista en ausencias, luego el de tónico-clónicas y, si ninguno dice que sí, el modelo de ahora
    f1_ponderada() la nota de Tang, con nuestro reparto de crisis o como si tuviéramos el suyo
"""

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

GRUPOS_4 = ('CF', 'GN', 'AB', 'CT')
NOMBRE_4 = {'CF': 'focales', 'GN': 'generalizadas', 'AB': 'ausencias', 'CT': 'tónico-clónicas'}
TIPOS_CT = ('tcsz', 'tnsz')
# Tang et al. (ICLR 2022), TUSZ v1.5.2, clips de 12 s: crisis de su examen y F1 ponderada (media de 5 semillas)
TANG_EXAMEN = {'CF': 297, 'GN': 114, 'AB': 49, 'CT': 61}
TANG_F1 = {'Dense-CNN': 0.576, 'CNN-LSTM': 0.633, 'LSTM': 0.652, 'DCRNN sin preentrenar': 0.710, 'DCRNN preentrenada': 0.746}


def grupo_de(notas):
    return np.where(notas.tipo.isin(TIPOS_CT), 'CT', notas.clase_tang)


def como_objetivo(clips):
    """El especialista aprende lo que esté marcado como 'AB': aquí se marcan las CT."""
    return clips.assign(clase_tang=np.where(clips.tipo.isin(TIPOS_CT), 'AB', 'otra'))


def cuatro(notas, es_ct):
    """notas: las del sistema de tres (con el especialista en ausencias). es_ct: lo que dice el especialista nuevo."""
    real, dice = grupo_de(notas), np.where((notas.prediccion != 'AB') & np.asarray(es_ct), 'CT', notas.prediccion)
    return pd.DataFrame({'crisis_id': notas.crisis_id.to_numpy(), 'patient': notas.patient.to_numpy(), 'tipo': notas.tipo.to_numpy(),
                         'clase_tang': real, 'prediccion': dice, 'acierto': real == dice})


def f1_ponderada(n, reparto=None):
    """reparto: {grupo: crisis}. Cada crisis pesa lo necesario para que el examen tenga ese reparto."""
    peso = None if reparto is None else n.clase_tang.map({g: reparto[g] / max(1, (n.clase_tang == g).sum()) for g in GRUPOS_4})
    return float(f1_score(n.clase_tang, n.prediccion, labels=list(GRUPOS_4), average='weighted', sample_weight=peso, zero_division=0))


def intervalo(n, cifra=f1_ponderada, veces=1000, semilla=42):
    """El 95 % central, sorteando pacientes."""
    partes, rng = [g for _, g in n.groupby('patient')], np.random.default_rng(semilla)
    v = [cifra(pd.concat([partes[i] for i in rng.integers(0, len(partes), len(partes))])) for _ in range(veces)]
    return float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))


def por_grupo(n):
    filas = {}
    for g in GRUPOS_4:
        es, dice = n.clase_tang == g, n.prediccion == g
        filas[g] = {'crisis': int(es.sum()), 'pacientes': n.patient[es].nunique(), 'acertadas': int((es & dice).sum()), 'falsas': int((~es & dice).sum()),
                    'F1': 2 * (es & dice).sum() / max(1, es.sum() + dice.sum())}
    return pd.DataFrame(filas).T


def f1_macro_4(n):
    return float(por_grupo(n).F1.mean())


def matriz_4(n):
    return pd.crosstab(n.clase_tang, n.prediccion).reindex(index=GRUPOS_4, columns=GRUPOS_4, fill_value=0).rename_axis(index='es', columns='dice')
