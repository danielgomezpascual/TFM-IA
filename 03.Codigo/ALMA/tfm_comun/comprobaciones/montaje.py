"""
¿Se puede adivinar el montaje (el equipo) con solo 💤? Si sí, el equipo deja huella en la señal y un detector puede
aprenderlo como atajo.

Motivo para cambiar: que cambie el modelo que adivina o cómo se reparten los pliegues.

En sencillo: si un modelo muy simple, mirando solo EEG sin crisis, sabe con qué equipo se grabó, la red también lo sabe.
Para no hacer trampa, el modelo nunca ve al paciente que tiene que adivinar (pliegues por paciente): si no, aprendería
"este paciente" y no "este equipo".
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def semaforo(auroc, no_se_ve, se_ve_mucho):
    """🟢 / 🟡 / 🔴 según cuánto se reconoce el montaje (umbrales de parametros.py, fijados antes de mirar)."""
    if auroc < no_se_ve:
        return '🟢 no se reconoce'
    return '🟡 se reconoce un poco' if auroc < se_ve_mucho else '🔴 se reconoce mucho'


def muestra_por_paciente(tabla, maximo, semilla):
    """Como mucho `maximo` filas de cada paciente, al azar con semilla (en el orden en que estaban)."""
    rng = np.random.default_rng(semilla)
    elegidos = [rng.choice(pos, min(len(pos), maximo), replace=False) for pos in tabla.groupby('patient').indices.values()]
    return tabla.iloc[np.sort(np.concatenate(elegidos))].reset_index(drop=True)


def adivinar_montaje(x, es_montaje, pacientes, pliegues, semilla):
    """AUROC de una regresión logística que adivina el montaje, con pliegues por paciente.

    Devuelve: (auroc, notas): la AUROC con todas las notas fuera de pliegue, y la nota de cada clip.
    """
    x = np.nan_to_num(np.asarray(x, dtype=np.float32))
    y = np.asarray(es_montaje, dtype=int)
    notas = np.full(len(y), np.nan)
    cortes = StratifiedGroupKFold(n_splits=pliegues, shuffle=True, random_state=semilla)
    for aprende, examina in cortes.split(x, y, groups=pacientes):
        modelo = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.1))
        modelo.fit(x[aprende], y[aprende])
        notas[examina] = modelo.predict_proba(x[examina])[:, 1]
    return float(roc_auc_score(y, notas)), notas


def auroc_por_paciente(notas, es_montaje, pacientes):
    """AUROC con UNA nota por paciente y montaje (la mediana de sus clips): ¿se reconoce el equipo con que se grabó a cada
    paciente? Un paciente grabado con los dos montajes cuenta una vez en cada uno."""
    t = (pd.DataFrame({'nota': notas, 'y': np.asarray(es_montaje, dtype=int), 'p': pacientes})
           .groupby(['p', 'y'], as_index=False).nota.median())
    return float(roc_auc_score(t.y, t.nota)) if t.y.nunique() == 2 else np.nan
