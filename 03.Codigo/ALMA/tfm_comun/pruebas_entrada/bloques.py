"""
Qué trozos de cada EDF hay que leer: se juntan los clips cercanos en bloques para leer cada EDF pocas veces.

Motivo para cambiar: que cambie cómo se agrupan los clips para leerlos.

En sencillo: leer un EDF tiene un coste fijo (abrirlo) y otro por segundo leído. Si dos clips están cerca, sale más a
cuenta leerlos de una vez; si están lejos, mejor leer dos trozos cortos que todo lo de en medio.
    Regla: dentro de un EDF, un clip va al bloque anterior si empieza menos de JUNTAR_SI_HUECO_S después de donde
    acaba el bloque y el bloque no pasa de MAX_BLOQUE_S.
"""

import numpy as np
import pandas as pd

from tfm_comun.pruebas_entrada.parametros import JUNTAR_SI_HUECO_S, MAX_BLOQUE_S


def bloques_lectura(clips, clip_s, juntar_si_hueco_s=JUNTAR_SI_HUECO_S, max_bloque_s=MAX_BLOQUE_S):
    """Los bloques de lectura: una fila por bloque con file, desde_s, hasta_s y las posiciones de sus clips.

    Parámetros:
        clips: una fila por clip con 'file' e 'inicio_edf_s' (segundo del EDF en que empieza). Su índice (0, 1, 2...)
            es la posición del clip en las matrices de medidas.
        clip_s: duración de un clip (60 en 🧒 CHB-MIT, 12 en 🏥 TUSZ).
    """
    orden = clips.sort_values(['file', 'inicio_edf_s'])
    filas = []
    for f, g in orden.groupby('file', sort=False):
        inicio, posiciones = g.inicio_edf_s.to_numpy(float), g.index.to_numpy()
        desde, hasta, actuales = inicio[0], inicio[0] + clip_s, [posiciones[0]]
        for t, p in zip(inicio[1:], posiciones[1:]):
            if t - hasta <= juntar_si_hueco_s and t + clip_s - desde <= max_bloque_s:
                hasta = max(hasta, t + clip_s)
                actuales.append(p)
            else:
                filas.append((f, desde, hasta, np.array(actuales)))
                desde, hasta, actuales = t, t + clip_s, [p]
        filas.append((f, desde, hasta, np.array(actuales)))
    return pd.DataFrame(filas, columns=['file', 'desde_s', 'hasta_s', 'posiciones'])
