"""Qué clases hay en unos datos o en unas notas: 4 (CF, GN, AB, CT), 3 (CF, GN, AB, con las CT dentro de GN)
o los 5 tipos finos del anexo (fnsz, cpsz, gnsz, absz, tcsz, F04.06).

Motivo para cambiar: que cambie cómo se sabe con cuántas clases se trabaja.

En sencillo: el resto del código (validación, cifras, mezcla) ya no da por hecho que hay 4 clases. Mira qué clases
hay de verdad y trabaja con ellas, siempre en el orden de CLASES_TANG. Como CT es la ÚLTIMA de esa lista, al quitarla
las demás conservan su número (CF 0, GN 1, AB 2): XGBoost y la red no necesitan nada más que saber que salen 3 notas.
    - En los datos de crisis: las clases que aparecen en la columna clase_tang.
    - En unas notas: las clases que tienen columna prob_<clase>.
Hay dos "familias" de clases, cada una con su orden fijo: las de Tang (CLASES_TANG) y los tipos finos del anexo
(TIPOS_ANEXO). El número de cada clase es su posición en su familia, así que nunca cambia aunque a un trozo de los
datos le falte alguna.
"""

import pandas as pd

from tfm_comun.clasificacion.parametros import CLASES_TANG, TIPOS_ANEXO


def familia(etiquetas):
    """El orden fijo al que pertenecen unas clases: CLASES_TANG o TIPOS_ANEXO."""
    vistas = set(pd.Series(etiquetas).unique())
    for orden in (CLASES_TANG, TIPOS_ANEXO):
        if vistas <= set(orden):
            return orden
    raise ValueError(f'Estas clases no son ni de Tang ni del anexo: {sorted(vistas)}')


def clases_presentes(etiquetas):
    """Las clases que aparecen en una lista o columna de clases, en el orden de su familia."""
    vistas = set(pd.Series(etiquetas).unique())
    orden = familia(etiquetas)
    clases = [c for c in orden if c in vistas]
    if orden is CLASES_TANG:
        assert clases == CLASES_TANG[:len(clases)], f'Solo se puede quitar la clase del final (CT); hay {clases}.'
    else:
        assert clases == TIPOS_ANEXO, f'En el anexo tienen que estar los {len(TIPOS_ANEXO)} tipos; hay {clases}.'
    return clases


def clases_de_notas(notas):
    """Las clases de unas notas: las que tienen columna prob_<clase>, en el orden de su familia."""
    return [c for c in CLASES_TANG + TIPOS_ANEXO if f'prob_{c}' in notas.columns]


def a_tres_clases(crisis):
    """Las crisis con las CT dentro de GN (F04.05.TUSZ). Guarda la clase de 4 en 'clase_4' para poder mirarlas aparte.

    Las tónicas (tnsz) y tónico-clónicas (tcsz) son, en TUSZ y en la clasificación de la ILAE, crisis de inicio
    generalizado: así las 3 clases coinciden con los grupos de inicio del TFM (♦️ focal, 🔷 generalizada, 🔹 ausencia).
    """
    from tfm_comun.clasificacion.parametros import CLASE_3_DE_TANG
    return crisis.assign(clase_4=crisis.clase_tang, clase_tang=crisis.clase_tang.map(CLASE_3_DE_TANG))


def juntar_ct_en_gn(notas):
    """Unas notas de 4 clases vistas como de 3, SIN reentrenar: la probabilidad de CT se suma a la de GN.

    Sirve para comparar: ¿es mejor entrenar ya con 3 clases o entrenar con 4 y juntar después?
    """
    t = notas.copy()
    t['clase_tang'] = t.clase_tang.replace({'CT': 'GN'})
    t['prob_GN'] = t.prob_GN + t.prob_CT
    t = t.drop(columns='prob_CT')
    clases = clases_de_notas(t)
    t['prediccion'] = [clases[i] for i in t[[f'prob_{c}' for c in clases]].to_numpy().argmax(axis=1)]
    t['acierto'] = t.prediccion == t.clase_tang
    return t
