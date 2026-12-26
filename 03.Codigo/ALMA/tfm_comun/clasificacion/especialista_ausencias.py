"""El especialista en ausencias: decide "¿es una ausencia?" por la forma y el ritmo, sin mirar la fuerza (F05.18.TUSZ).

Motivo para cambiar: que cambie cómo aprende el especialista o cómo se junta con el modelo de ahora.

Como en un hospital: el médico general (el modelo de ahora) sigue decidiendo entre focal y generalizada; solo para las ausencias
se pregunta al especialista, y manda él.
    medidas()      160 de la forma del espectro, quitando la fuerza media del clip, + 15 de ritmo (ritmo_ausencias.py)
    entrenar()     un XGBoost por pliegue, con los clips y sus copias flojas. Ajustes fijos: no se busca el mejor.
    listones()     a partir de qué seguridad dice "ausencia", por turnos: el de cada pliegue se elige con los otros cuatro
    juntar()       la respuesta final de los dos
"""

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from tfm_comun.linea_base.medidas_clip import medidas_de_clips

AJUSTES = {'n_estimators': 300, 'max_depth': 4, 'learning_rate': 0.05, 'min_child_weight': 5, 'subsample': 0.8, 'colsample_bytree': 0.5}
LISTONES = np.round(np.arange(0.05, 0.96, 0.05), 2)
VERSIONES = {'forma y ritmo': (True, True), 'solo forma': (True, False), 'solo ritmo': (False, True)}
PRINCIPAL = 'forma y ritmo'


def medidas(lfft, ritmo, version=PRINCIPAL):
    x = np.asarray(lfft, np.float32)
    x = x - np.nanmean(x, axis=(1, 2, 3), keepdims=True)                         # en logaritmos, restar la media = quitar la fuerza
    forma, con_ritmo = VERSIONES[version]
    return np.concatenate([p for p, va in ((medidas_de_clips(x, 'ninguna') if forma else None, forma), (ritmo, con_ritmo)) if va], axis=1).astype(np.float32)


def entrenar(clips, x, x_copia, con_copia):
    """{pliegue: XGBoost}: cada uno aprende con los otros cuatro pliegues (clips y copias flojas)."""
    es, modelos = (clips.clase_tang == 'AB').to_numpy(), {}
    for k in sorted(int(p) for p in clips.pliegue.unique()):
        a = (clips.pliegue != k).to_numpy()
        b = a & con_copia
        y = np.r_[es[a], es[b]].astype(int)
        peso = np.where(y == 1, len(y) / (2 * y.sum()), len(y) / (2 * (len(y) - y.sum())))
        modelos[k] = XGBClassifier(objective='binary:logistic', tree_method='hist', random_state=42, n_jobs=-1, **AJUSTES).fit(
            np.concatenate([x[a], x_copia[b]]), y, sample_weight=peso)
    return modelos


def preguntar(modelos, clips, x):
    """Lo seguro que está de que es ausencia (0-1). A cada paciente le contesta el que no lo vio."""
    p = np.full(len(clips), np.nan)
    for k, m in modelos.items():
        s = (clips.pliegue == k).to_numpy()
        if s.any():
            p[s] = m.predict_proba(x[s])[:, 1]
    assert np.isfinite(p).all()
    return p


def _f1(es, dice):
    return 2 * (es & dice).sum() / max(1, es.sum() + dice.sum())


def listones(examenes):
    """{pliegue: listón}. examenes: [(clips, seguridad)]; gana el de mejor F1 media de ausencias en los OTROS pliegues."""
    pliegues = sorted(int(k) for k in examenes[0][0].pliegue.unique())

    def nota(k, u):
        return np.mean([_f1((c.clase_tang == 'AB').to_numpy()[s], (p >= u)[s]) for c, p in examenes for s in [(c.pliegue != k).to_numpy()]])
    return {k: float(max(LISTONES, key=lambda u: nota(k, u))) for k in pliegues}


def juntar(notas, seguridad, liston_de, nombre='con especialista'):
    """notas: las del modelo de ahora, en el mismo orden. Si el especialista llega a su listón, es ausencia; si no, decide el
    modelo de ahora entre focal y generalizada. Las probabilidades se colocan para que la mayor sea siempre la elegida."""
    u = notas.pliegue.map(liston_de).to_numpy(float)
    ab = np.where(seguridad >= u, 0.5 + 0.5 * (seguridad - u) / (1 - u), 0.5 * seguridad / u)          # el listón queda en 0,5
    resto = notas[['prob_CF', 'prob_GN']].to_numpy(float)
    resto = resto / resto.sum(axis=1, keepdims=True)
    es = seguridad >= u
    ab = np.where(es, np.maximum(ab, 0.5001), np.minimum(ab, 0.33 * np.ones_like(ab)))
    salida = notas.assign(modelo=nombre, seguridad_ausencia=seguridad, prob_CF=(1 - ab) * resto[:, 0], prob_GN=(1 - ab) * resto[:, 1], prob_AB=ab)
    salida['prediccion'] = np.where(es, 'AB', np.where(resto[:, 0] >= resto[:, 1], 'CF', 'GN'))
    return salida.assign(acierto=salida.prediccion == salida.clase_tang)


def guardar(modelos, liston_de, carpeta):
    carpeta.mkdir(parents=True, exist_ok=True)
    for k, m in modelos.items():
        m.save_model(carpeta / f'especialista_pliegue_{k}.json')
    pd.Series(liston_de, name='liston').rename_axis('pliegue').to_csv(carpeta / 'listones.csv')
