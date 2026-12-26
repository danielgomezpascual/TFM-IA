"""
Los exámenes de práctica: antes de encender la alarma, ¿funciona con este niño?

Motivo para cambiar: que cambie cómo se practica o cuándo se enciende la alarma.

Para decidir en una crisis solo se usa lo que esa crisis puede estudiar. Se aparta una de las crisis del estudio, se aprende con las demás y se
pregunta por la apartada. Es como hacer simulacros en casa antes del examen: si los suspendes, mejor no presumir.
"""

import pandas as pd

from tfm_comun.prediccion.justo.examen import reparto_vecino
from tfm_comun.prediccion.justo.juzgar import auc_por_ronda
from tfm_comun.prediccion.menos_alarmas import parametros as P

PASO = 100                 # número de una práctica = 100 × ronda del examen + ronda que se practica


def examenes_de_practica(reparto, examen, limpias):
    """El reparto de todas las prácticas, con 'ronda' = PASO × ronda del examen + ronda practicada.

    reparto: el del examen (con el estudio de siempre o solo el pasado). examen, limpias: los de justo.examen.reparto_vecino().
    Cada práctica es un examen justo en pequeño: la crisis apartada frente a la calma de sus 8 h de alrededor, SOLO con clips del estudio.
    Solo se practica con crisis limpias. Si no hay calma o crisis suficientes, esa práctica no existe.
    """
    partes = []
    for (nino, ronda), r in reparto.groupby(['patient', 'ronda'], sort=False):
        estudio = examen[(examen.patient == nino) & examen.id_clip.isin(r.id_clip[r.entrenar])]
        rondas = estudio[estudio.clase == 'preictal'].ronda.unique()
        posibles = limpias[[k for k in limpias.index if k[0] == nino and k[1] in rondas]]
        if posibles.sum() == 0 or len(rondas) < 2:                      # hace falta otra crisis de la que aprender
            continue
        try:
            practica, _ = reparto_vecino(estudio, posibles)
        except ValueError:                                              # ninguna práctica tiene calma suficiente
            continue
        partes.append(practica.assign(ronda=PASO * ronda + practica.ronda))
    assert partes, 'Con estos niños no se puede hacer ningún simulacro: prueba con chb01 y chb05, o con todos.'
    return pd.concat(partes, ignore_index=True)


def decidir(notas_practica, rondas):
    """¿Se enciende la alarma en cada crisis del examen? rondas: índice (patient, ronda) del examen.

    Devuelve una fila por crisis: cuántas prácticas ha hecho, su AUC media y si se enciende. Sin prácticas no se enciende: no ha demostrado nada.
    """
    a = auc_por_ronda(notas_practica)
    a.index = pd.MultiIndex.from_tuples([(n, r // PASO) for n, r in a.index], names=['patient', 'ronda'])
    t = a.groupby(level=['patient', 'ronda']).agg(['size', 'mean']).set_axis(['practicas', 'auc_practica'], axis=1).reindex(rondas)
    t['practicas'] = t.practicas.fillna(0).astype(int)
    return t.assign(encendida=t.auc_practica >= P.AUC_PRACTICA)
