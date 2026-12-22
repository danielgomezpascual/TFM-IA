"""
Grupos de niños para las redes generales: qué niños examina cada red y con cuáles aprende (F03.04.CHB).

Motivo para cambiar: que cambie cómo se reparten los niños entre las redes generales.

Imagen: fase_03_prediccion/chbmit/img/una_red_por_nino.png

En sencillo: la red que pone nota a un niño NO puede haber visto nunca a ese niño. Por eso los niños se reparten en
grupos: la red de un grupo aprende con todos los niños de los OTROS grupos y solo examina a los de su grupo.
    - Con n_grupos=None, cada persona es su propio grupo: una red por niño, que aprende con todos los demás.
    - chb01 y chb21 son la misma niña (dataset/chbmit/pacientes.py: MISMA_PERSONA). Van siempre en el mismo grupo:
      si la red de chb01 hubiera aprendido con chb21, habría visto a la niña del examen.
"""

import numpy as np
import pandas as pd

from tfm_comun.dataset.chbmit.pacientes import MISMA_PERSONA


def persona(nino):
    """La persona de un niño: chb21 -> chb01 (la misma niña); el resto, él mismo."""
    return MISMA_PERSONA.get(nino, nino)


def repartir_ninos(ninos, n_grupos=None, semilla=0):
    """Tabla con una fila por niño: patient, persona y grupo ('g01', 'g02'...).

    n_grupos=None: un grupo por persona (en orden). Con un número: las personas se reparten al azar (siempre igual
    con la misma semilla) en n_grupos grupos lo más iguales posible.
    """
    t = pd.DataFrame({'patient': sorted(set(ninos))})
    t['persona'] = t.patient.map(persona)
    personas = sorted(t.persona.unique())
    if n_grupos is None or n_grupos >= len(personas):
        numero = {p: k for k, p in enumerate(personas)}
    else:
        orden = np.random.default_rng(semilla).permutation(personas)
        numero = {p: k % n_grupos for k, p in enumerate(orden)}
    t['grupo'] = t.persona.map(lambda p: f'g{numero[p] + 1:02d}')
    return t


def ninos_para_aprender(grupos, grupo):
    """Los niños con los que aprende la red de un grupo: todos los que NO son de ese grupo."""
    return sorted(grupos.loc[grupos.grupo != grupo, 'patient'])


def ninos_del_grupo(grupos, grupo):
    """Los niños que examina la red de un grupo."""
    return sorted(grupos.loc[grupos.grupo == grupo, 'patient'])
