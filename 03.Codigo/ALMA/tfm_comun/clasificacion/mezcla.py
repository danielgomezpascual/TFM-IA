"""Mezcla de dos modelos de clasificación: la media de sus probabilidades (F04.03.TUSZ §8b).

Motivo para cambiar: que cambie cómo se juntan las notas de dos modelos.

En sencillo: cada crisis tiene, de cada modelo, una probabilidad para cada clase. La mezcla pone a cada clase la media
(con peso) de las dos probabilidades y elige la más alta. Si un modelo duda y el otro lo tiene claro, gana el que lo
tiene claro; si se equivocan en crisis distintas, se corrigen el uno al otro. Es la misma receta que el detector de
F03.10.TUSZ (DCRNN + XGBoost).
"""

import numpy as np

from tfm_comun.clasificacion.clases import clases_de_notas


def mezclar(notas_a, notas_b, peso_b=0.5, nombre='mezcla'):
    """Notas de la mezcla: (1 - peso_b) · probabilidades de a + peso_b · probabilidades de b, crisis a crisis.

    Las dos tablas tienen que tener las mismas crisis (crisis_id). Devuelve una tabla como la de cualquier modelo
    (columnas de b, con modelo = nombre, las probabilidades mezcladas, la clase elegida y si acierta).
    """
    a_ = notas_a.sort_values('crisis_id').reset_index(drop=True)
    b_ = notas_b.sort_values('crisis_id').reset_index(drop=True)
    assert (a_.crisis_id.to_numpy() == b_.crisis_id.to_numpy()).all(), 'Los dos modelos deben tener las mismas crisis.'
    assert (a_.clase_tang.to_numpy() == b_.clase_tang.to_numpy()).all(), 'Las dos tablas no tienen las mismas clases reales.'
    clases = clases_de_notas(b_)
    assert clases == clases_de_notas(a_), 'Los dos modelos deben tener las mismas clases.'
    columnas = [f'prob_{c}' for c in clases]
    mezcla = b_.copy()
    mezcla['modelo'] = nombre
    mezcla[columnas] = (1 - peso_b) * a_[columnas].to_numpy() + peso_b * b_[columnas].to_numpy()
    mezcla['prediccion'] = np.array(clases)[mezcla[columnas].to_numpy().argmax(axis=1)]
    mezcla['acierto'] = mezcla.prediccion == mezcla.clase_tang
    return mezcla
