"""La receta nueva de XGBoost: solo focal o generalizada, con los ajustes elegidos por turnos (F05.29.TUSZ).

Motivo para cambiar: que cambie la lista de ajustes, el peso de cada paciente o cómo se elige.

Hasta ahora los ajustes se pusieron a mano y cada CRISIS pesaba lo mismo: un paciente con 100 crisis mandaba 100 veces más
que uno con 1. Aquí:
    pesos()     tres formas de repartir el peso entre pacientes (REPARTOS)
    LISTA       12 candidatos escritos ANTES de entrenar: 4 formas de árbol × 3 repartos del peso
    elegir()    por turnos: para examinar el pliegue k se elige con los otros cuatro, sin que k intervenga nunca.
                Decide la AUC por paciente, la misma cifra que decide en el notebook
    aprender()  el modelo final de cada pliegue, con su candidato elegido y tres semillas
"""

import itertools

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from tfm_comun.clasificacion.regla_mejora import CLASES_QUE_DECIDEN
from tfm_comun.clasificacion.tipo_sesion import auc_por_paciente

ARBOLES = {
    'como ahora': {'max_depth': 3, 'n_estimators': 300, 'learning_rate': 0.05, 'colsample_bytree': 0.8},
    'más sencillo': {'max_depth': 2, 'n_estimators': 200, 'learning_rate': 0.05, 'colsample_bytree': 0.5, 'min_child_weight': 20},
    'con más freno': {'max_depth': 3, 'n_estimators': 300, 'learning_rate': 0.03, 'colsample_bytree': 0.3, 'min_child_weight': 30, 'reg_lambda': 10},
    'más hondo, con freno': {'max_depth': 5, 'n_estimators': 300, 'learning_rate': 0.03, 'colsample_bytree': 0.3, 'min_child_weight': 30, 'reg_lambda': 10},
}
REPARTOS = {'cada crisis igual': 0.0, 'a medio camino': 0.5, 'cada paciente igual': 1.0}     # peso = 1 / (crisis del paciente) ^ número
LISTA = list(itertools.product(ARBOLES, REPARTOS))
SEMILLAS = (42, 43, 44)


def pesos(clips, reparto):
    """El peso de cada clip. Dentro de cada tipo se reparte entre pacientes según `reparto`; los dos tipos suman lo mismo.

    'a medio camino': un paciente con 100 crisis manda 10 veces más que uno con 1 (ni 100 ni 1).
    """
    w = (1 / clips.groupby('patient').patient.transform('size').to_numpy(float) ** REPARTOS[reparto])
    es = (clips.clase_tang == 'GN').to_numpy()
    w = np.where(es, w / w[es].sum(), w / w[~es].sum())
    return (w / w.mean()).astype(np.float32)


def _ajustar(clips, x, arbol, reparto, semilla):
    return XGBClassifier(objective='binary:logistic', tree_method='hist', subsample=0.8, random_state=semilla, n_jobs=-1, **ARBOLES[arbol]).fit(
        x, (clips.clase_tang == 'GN').to_numpy(int), sample_weight=pesos(clips, reparto))


def _nota(clips, p):
    return auc_por_paciente(pd.DataFrame({'patient': clips.patient.to_numpy(), 'clase_tang': clips.clase_tang.to_numpy(), 'prob_GN': p, 'prob_CF': 1 - p}))


def elegir(clips, x, avisar=None):
    """(tabla con la AUC por paciente de cada candidato en cada pliegue, {pliegue: candidato elegido}).

    Para el pliegue k: con los otros cuatro se hace una validación cruzada (se aprende con tres y se examina el cuarto).
    El modelo que no ve ni k ni j sirve para las dos cuentas, así que se entrena una sola vez.
    """
    sirve = clips.clase_tang.isin(CLASES_QUE_DECIDEN).to_numpy()
    c, x = clips[sirve].reset_index(drop=True), x[sirve]
    pliegue, pliegues = c.pliegue.to_numpy(), sorted(int(k) for k in c.pliegue.unique())
    filas = {}
    for candidato in LISTA:
        dicho = {k: np.full(len(c), np.nan) for k in pliegues}                    # dicho[k]: lo que se dice sin usar nunca el pliegue k
        for k, j in itertools.combinations(pliegues, 2):
            a = ~np.isin(pliegue, (k, j))
            m = _ajustar(c[a], x[a], *candidato, SEMILLAS[0])
            for fuera, examen in ((k, j), (j, k)):
                s = pliegue == examen
                dicho[fuera][s] = m.predict_proba(x[s])[:, 1]
            if avisar:
                avisar()
        filas[candidato] = {k: _nota(c[pliegue != k], dicho[k][pliegue != k]) for k in pliegues}
    tabla = pd.DataFrame(filas).T
    tabla.index.names = ['árbol', 'peso']
    return tabla, {k: tabla[k].idxmax() for k in pliegues}


def aprender(clips, x, elegidos, avisar=None):
    """La probabilidad de generalizada de cada clip (media de las semillas). A cada paciente le contesta quien no lo vio."""
    sirve, p = clips.clase_tang.isin(CLASES_QUE_DECIDEN).to_numpy(), np.zeros(len(clips))
    for k, candidato in elegidos.items():
        examen = (clips.pliegue == k).to_numpy()
        a = sirve & ~examen
        for semilla in SEMILLAS:
            p[examen] += _ajustar(clips[a], x[a], *candidato, semilla).predict_proba(x[examen])[:, 1] / len(SEMILLAS)
            if avisar:
                avisar()
    return p
