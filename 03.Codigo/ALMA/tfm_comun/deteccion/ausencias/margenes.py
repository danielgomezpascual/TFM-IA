"""
Cuánto 💤 interictal le queda a cada paciente con cada margen alrededor de las crisis, ANTES de leer ninguna señal.

Motivo para cambiar: que cambie cómo se cuentan los segundos libres de un fichero.

En sencillo: alrededor de cada crisis se quita una franja (el margen), antes y después, porque ahí la señal puede estar
ya alterada. Con un margen grande y crisis en racha (como las ausencias, a veces una por minuto), a un paciente casi no
le queda señal normal. Esto lo cuenta para varios márgenes y así se elige con datos, sin entrenar nada.

Las franjas prohibidas son las de F02.03.TUSZ (dataset/tusz/validacion.zonas_dudosas): los primeros segundos de cada
fichero y el margen de las crisis del mismo fichero y de los otros ficheros de la sesión (suelen ir seguidos).
"""

import pandas as pd

from tfm_comun.dataset.tusz.validacion import zonas_dudosas


def _union(intervalos, fin):
    """Segundos cubiertos por la unión de unos intervalos (a, b), recortados a [0, fin]."""
    total, cursor = 0.0, 0.0
    for a, b in sorted((max(0.0, a), min(fin, b)) for a, b in intervalos):
        if b <= cursor:
            continue
        total += b - max(a, cursor)
        cursor = b
    return total


def segundos_libres(edfs, crisis, margen_s, descarte_inicio_s):
    """Segundos de 💤 interictal posible de cada fichero con un margen: Serie {fichero: segundos}.

    Parámetros:
        edfs: edfs_tusz.csv (F01.01.TUSZ), con 'file' y 'edf_dur_s'.
        crisis: crisis_tusz.csv (F01.01.TUSZ), TODAS (también las cortas: cuentan para el margen).
        margen_s: franja que se quita antes y después de cada crisis. descarte_inicio_s: arranque del filtro.
    Ejemplo: un fichero de 600 s con una crisis del segundo 300 al 306 y margen 60 -> 600 - 10 - 126 = 464 s.
    """
    zonas = zonas_dudosas(edfs, crisis, margen_s, margen_s, descarte_inicio_s)
    duracion = edfs.set_index('file').edf_dur_s
    return pd.Series({f: duracion[f] - _union(zonas.get(f, []), duracion[f]) for f in duracion.index}, name='segundos')


def tabla_margenes(edfs, crisis, margenes_s, descarte_inicio_s, tipo):
    """Una fila por paciente: horas grabadas, crisis de `tipo` y horas de 💤 que quedan con cada margen.

    Parámetros:
        edfs, crisis: las de F01.01.TUSZ, SOLO de los pacientes que se quieran contar.
        margenes_s: los márgenes a probar (p. ej. (0, 30, 60, 120, 300)). tipo: 'absz'.
    Devuelve: DataFrame (índice: paciente) con 'split', 'horas grabadas', 'crisis <tipo>', 'otras crisis' y una
        columna '💤 h con margen <m> s' por margen.
    """
    por_fichero = edfs.set_index('file')[['patient', 'split']]
    tabla = edfs.groupby('patient').agg(split=('split', 'first'), horas=('edf_dur_s', 'sum'))
    tabla['horas'] = tabla.horas / 3600
    tabla[f'crisis {tipo}'] = crisis[crisis.label == tipo].groupby('patient').size()
    tabla['otras crisis'] = crisis[crisis.label != tipo].groupby('patient').size()
    for m in margenes_s:
        libres = segundos_libres(edfs, crisis, m, descarte_inicio_s)
        tabla[f'💤 h con margen {m} s'] = libres.groupby(por_fichero.patient).sum() / 3600
    tabla = tabla.rename(columns={'horas': 'horas grabadas'}).fillna({f'crisis {tipo}': 0, 'otras crisis': 0})
    return tabla.astype({f'crisis {tipo}': int, 'otras crisis': int})
