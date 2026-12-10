"""
Qué pacientes se apartan en cada pliegue para VALIDAR (saber cuándo parar), en la red de la rama.

Motivo para cambiar: que cambie cómo se eligen los pacientes de validación.

En sencillo: como en el detector general (red/general/validacion.py), se apartan pacientes ENTEROS. Pero aquí hay que
apartar a alguno con ausencias: si no, la validación no tendría ni una ausencia y no se podría medir nada. Se apartan 2
de los 11 que aprenden en ese pliegue y un 10 % de los demás. Siempre los mismos con la misma semilla.
"""

import numpy as np


def apartar(filas, n_con_ausencias, fraccion_otros, semilla):
    """(aprende, valida): máscaras sobre `filas` (con 'patient' y 'clase'), separando pacientes enteros."""
    rng = np.random.default_rng(semilla)
    con = np.array(sorted(filas.loc[filas.clase.eq('ausencia'), 'patient'].unique()))
    sin = np.array(sorted(set(filas.patient) - set(con)))
    elegidos = list(rng.choice(con, size=min(n_con_ausencias, max(len(con) - 1, 0)), replace=False))
    n = int(round(fraccion_otros * len(sin)))
    elegidos += list(rng.choice(sin, size=min(n, len(sin)), replace=False)) if n else []
    valida = filas.patient.isin(elegidos).to_numpy()
    return ~valida, valida
