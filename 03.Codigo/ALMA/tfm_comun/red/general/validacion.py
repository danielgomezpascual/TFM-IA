"""
Apartar unos pacientes del entrenamiento para VALIDAR: saber cuándo parar sin mirar el examen.

Motivo para cambiar: que cambie cómo se eligen los pacientes de validación.

En sencillo: es el "examen de prueba" de la red. Al acabar cada época se le pregunta por unos pacientes que no usa
para aprender; cuando deja de mejorar con ellos, se para. Se apartan PACIENTES enteros (no clips sueltos): si un
paciente estuviera a la vez en aprender y validar, la red "lo reconocería" y la validación saldría demasiado buena.
Solo se apartan pacientes con las dos clases (si no, no se puede medir su AUC).
"""

import numpy as np

from tfm_comun.red.general.parametros import FRACCION_VALIDACION


def apartar_validacion(entreno, fraccion=FRACCION_VALIDACION, semilla=0):
    """(aprende, valida): máscaras booleanas sobre las filas de `entreno`, separando pacientes enteros.

    Parámetros:
        entreno: filas para entrenar (con 'patient' y 'clase'). fraccion: parte de los pacientes que valida.
        semilla: qué pacientes salen (siempre los mismos con la misma semilla).
    """
    clases = entreno.groupby('patient').clase.nunique()
    candidatos = np.array(sorted(clases[clases == 2].index))
    n = max(1, int(round(fraccion * clases.size)))
    elegidos = np.random.default_rng(semilla).choice(candidatos, size=min(n, len(candidatos)), replace=False)
    valida = entreno.patient.isin(elegidos).to_numpy()
    return ~valida, valida
