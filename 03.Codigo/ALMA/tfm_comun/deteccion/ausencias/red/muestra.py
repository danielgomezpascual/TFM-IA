"""
Qué clips aprenden en la red de la rama: todas las ausencias y, del resto, como mucho N por paciente y grupo.

Motivo para cambiar: que cambie cómo se submuestrean los negativos.

En sencillo: en F03.14.TUSZ hay unos 120.000 clips que pueden aprender, y solo ~380 son ausencias. A XGBoost le da
igual; a una red, cada época con todos tardaría minutos, y son 12 pliegues × 3 semillas. Como en un examen de
prácticas: no hace falta hacer los 120.000 ejercicios, basta con unos cuantos de cada tipo y de cada persona.
La muestra se saca UNA vez (semilla fija) y sirve para todos los pliegues: cada pliegue usa la parte que no es suya.
"""

import numpy as np
import pandas as pd


def submuestra(clips, maximo, semilla):
    """Máscara de los clips que aprenden (de los que pueden aprender, clips.puede_aprender).

    Todas las 🟩 ausencias; de cada otro grupo (grupo_entreno), como mucho `maximo` clips por paciente, al azar.
    """
    rng = np.random.default_rng(semilla)
    elegido = np.zeros(len(clips), dtype=bool)
    pueden = clips[clips.puede_aprender.to_numpy(bool)]
    for (grupo, _), g in pueden.groupby(['grupo_entreno', 'patient'], sort=True):
        posiciones = clips.index.get_indexer(g.index)
        if grupo == 'ausencia' or len(g) <= maximo:
            elegido[posiciones] = True
        else:
            elegido[rng.choice(posiciones, size=maximo, replace=False)] = True
    return elegido


def resumen(clips, elegido):
    """Una fila por grupo: clips que podían aprender, los elegidos y pacientes."""
    p = clips[clips.puede_aprender.to_numpy(bool)]
    e = clips[elegido]
    return pd.DataFrame({'pueden aprender': p.groupby('grupo_entreno').size(), 'aprenden': e.groupby('grupo_entreno').size(),
                         'pacientes': e.groupby('grupo_entreno').patient.nunique()}).fillna(0).astype(int)
