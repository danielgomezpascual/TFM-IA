"""Cifras de la clasificación: F1 ponderada, F1 macro, nota por clase, matriz de confusión e intervalos.

Motivo para cambiar: que cambie cómo se mide la clasificación.

En sencillo:
    F1 de una clase   mezcla dos preguntas: de las crisis que SON de esa clase, ¿cuántas encuentra? (sensibilidad) y
                      de las que DICE que son de esa clase, ¿cuántas lo son? (precisión). 1 = perfecto, 0 = nada.
    F1 ponderada      la media de las F1 de cada clase, pesada por cuántas crisis tiene. La de Tang. Como CF tiene el
                      72 % de las crisis, casi solo mira CF.
    F1 macro          la media de las 4 F1, todas igual. Aquí AB y CT no se pueden esconder.
    Exactitud equilibrada  la media de las sensibilidades de las 4 clases (azar = 0,25).
    AUC de una clase  ¿pone más probabilidad de esa clase a sus crisis que a las demás? (0,5 = azar, 1 = perfecto).
                      No depende de qué clase "gana" en cada crisis: sirve aunque el modelo nunca la elija.
Con 3 clases (CT dentro de GN, F04.05) todo funciona igual: las clases se leen de las columnas prob_<clase> de las notas.
Intervalos: se sortean pacientes con reemplazo (no crisis), porque las crisis de un mismo paciente se parecen entre sí.
En los sorteos las cifras se calculan con numpy (_cifras_rapidas): dan lo mismo que cifras() y van decenas de veces más rápido.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (balanced_accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support,
                             roc_auc_score)

from tfm_comun.clasificacion.clases import clases_de_notas


def auc_clase(notas, clase):
    """AUC de una clase frente a las demás con su probabilidad (NaN si en las notas no hay de las dos)."""
    es = (notas.clase_tang == clase).to_numpy()
    if es.all() or not es.any():
        return np.nan
    return float(roc_auc_score(es, notas[f'prob_{clase}']))


def cifras(notas):
    """Las cifras de un modelo (todas las notas juntas): diccionario."""
    y, p, clases = notas.clase_tang, notas.prediccion, clases_de_notas(notas)
    return {'F1 ponderada': f1_score(y, p, labels=clases, average='weighted', zero_division=0),
            'F1 macro': f1_score(y, p, labels=clases, average='macro', zero_division=0),
            'exactitud': float((y == p).mean()),
            'exactitud equilibrada': balanced_accuracy_score(y, p),
            **{f'AUC {c}': auc_clase(notas, c) for c in clases}}


def por_clase(notas):
    """Por clase: crisis, pacientes, sensibilidad (cuántas encuentra), precisión y F1."""
    clases = clases_de_notas(notas)
    precision, sensibilidad, f1, n = precision_recall_fscore_support(notas.clase_tang, notas.prediccion, labels=clases,
                                                                     zero_division=0)
    pacientes = notas.groupby('clase_tang').patient.nunique().reindex(clases)
    return pd.DataFrame({'crisis': n, 'pacientes': pacientes.to_numpy(), 'sensibilidad': sensibilidad,
                         'precisión': precision, 'F1': f1}, index=clases)


def matriz(notas, normalizar=True):
    """Matriz de confusión: filas = clase real, columnas = clase dicha. Normalizada por fila (cada fila suma 1)."""
    clases = clases_de_notas(notas)
    m = confusion_matrix(notas.clase_tang, notas.prediccion, labels=clases).astype(float)
    if normalizar:
        m = m / np.maximum(m.sum(axis=1, keepdims=True), 1)
    return pd.DataFrame(m, index=clases, columns=clases)


def _muestras_pacientes(notas, veces, semilla):
    """Índices de filas de cada repetición, sorteando pacientes con reemplazo."""
    rng = np.random.default_rng(semilla)
    filas = notas.reset_index(drop=True).groupby('patient').indices
    pacientes = np.array(list(filas))
    for _ in range(veces):
        elegidos = rng.choice(pacientes, size=len(pacientes), replace=True)
        yield np.concatenate([filas[p] for p in elegidos])


def _codigos(notas):
    """Las notas en números para ir rápido: clase real, clase dicha (0, 1, 2..., en el orden de sus clases),
    probabilidades y la lista de clases."""
    clases = clases_de_notas(notas)
    codigo = {c: i for i, c in enumerate(clases)}
    return (notas.clase_tang.map(codigo).to_numpy(), notas.prediccion.map(codigo).to_numpy(),
            notas[[f'prob_{c}' for c in clases]].to_numpy(), clases)


def _cifras_rapidas(y, p, prob, clases, pedidas=None):
    """Las cifras de cifras() (y la F1 de cada clase) con numpy, para los sorteos. Mismo resultado que cifras().

    pedidas: lista de cifras que hacen falta (None = todas). Las AUC son lo más lento: solo se calculan si se piden.
    """
    k = len(clases)
    m = np.bincount(y * k + p, minlength=k * k).reshape(k, k).astype(float)
    reales, dichas, aciertos = m.sum(1), m.sum(0), np.diag(m)
    hay = reales > 0
    f1 = np.divide(2 * aciertos, reales + dichas, out=np.zeros(k), where=(reales + dichas) > 0)
    fila = {'F1 ponderada': float((f1 * reales).sum() / max(reales.sum(), 1)),
            'F1 macro': float(f1.mean()),
            'exactitud': float(aciertos.sum() / max(m.sum(), 1)),
            'exactitud equilibrada': float((aciertos[hay] / reales[hay]).mean())}
    for i, c in enumerate(clases):
        if pedidas is None or f'AUC {c}' in pedidas:
            es = y == i
            fila[f'AUC {c}'] = np.nan if (es.all() or not es.any()) else float(roc_auc_score(es, prob[:, i]))
    fila.update({f'F1 {c}': float(v) for c, v in zip(clases, f1)})
    return fila


def intervalos(notas, veces=1000, nivel=0.95, semilla=42):
    """Intervalo de cada cifra de cifras() y de la F1 de cada clase, sorteando pacientes. Tabla: valor, desde, hasta."""
    notas = notas.reset_index(drop=True)
    y, p, prob, clases = _codigos(notas)
    valores = pd.DataFrame([_cifras_rapidas(y[idx], p[idx], prob[idx], clases) for idx in _muestras_pacientes(notas, veces, semilla)])
    centro = {**cifras(notas), **{f'F1 {c}': v for c, v in por_clase(notas).F1.items()}}
    a = (1 - nivel) / 2
    return pd.DataFrame({'valor': pd.Series(centro), 'desde': valores.quantile(a), 'hasta': valores.quantile(1 - a)}).loc[list(centro)]


def diferencia(notas_a, notas_b, cifra='F1 macro', veces=1000, nivel=0.95, semilla=42):
    """Cuánto mejora a sobre b en una cifra, con intervalo (mismos pacientes sorteados para los dos: por parejas).

    Devuelve: (diferencia, desde, hasta). Si 'desde' > 0, a gana a b con claridad.
    """
    a_ = notas_a.sort_values('crisis_id').reset_index(drop=True)
    b_ = notas_b.sort_values('crisis_id').reset_index(drop=True)
    assert (a_.crisis_id.to_numpy() == b_.crisis_id.to_numpy()).all(), 'Los dos modelos deben tener las mismas crisis.'
    (ya, pa, qa, ca), (yb, pb, qb, cb) = _codigos(a_), _codigos(b_)
    difs = [_cifras_rapidas(ya[i], pa[i], qa[i], ca, [cifra])[cifra] - _cifras_rapidas(yb[i], pb[i], qb[i], cb, [cifra])[cifra]
            for i in _muestras_pacientes(a_, veces, semilla)]
    q = (1 - nivel) / 2
    return cifras(a_)[cifra] - cifras(b_)[cifra], float(np.nanquantile(difs, q)), float(np.nanquantile(difs, 1 - q))


def por_pliegue(notas):
    """Las cifras de cada pliegue por separado (para ver cuánto bailan)."""
    tabla = pd.DataFrame({int(k): cifras(g) for k, g in notas.groupby('pliegue')}).T.rename_axis('pliegue')
    return tabla[['F1 ponderada', 'F1 macro', 'exactitud', 'exactitud equilibrada']]


def sensibilidad_por_grupo(notas, columna):
    """Sensibilidad (aciertos) por el valor de una columna dentro de cada clase, p. ej. por tipo fino o por relleno."""
    g = notas.groupby(['clase_tang', columna])
    return pd.DataFrame({'crisis': g.size(), 'aciertos': g.acierto.sum(), 'sensibilidad': g.acierto.mean()})
