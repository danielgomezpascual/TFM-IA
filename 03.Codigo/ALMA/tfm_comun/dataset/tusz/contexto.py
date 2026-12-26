"""
Contexto alrededor de cada crisis: el tramo ⚡ ictal lleva unos segundos de EEG de antes y de después de la crisis.

Motivo para cambiar: que cambie cuánto contexto se guarda alrededor de cada crisis.

En sencillo: para que la red aprenda a ver una crisis corta MEZCLADA con EEG normal (como en un fichero de verdad),
hay que guardar también un poco de lo que la rodea. Es como recortar una foto de una persona dejando algo de fondo
alrededor, en vez de recortar justo por su silueta. Con ese fondo, F02.05 corta clips de 12 s con la crisis en
cualquier posición (al principio, en medio o al final del clip). Plan "crisis débiles y cortas", 2026-12-10.

Reglas:
    - CONTEXTO_S segundos antes y después de la crisis (12 s = un clip de 🏥 TUSZ: la crisis puede quedar en
      cualquier punto del clip).
    - Nunca fuera del fichero.
    - Nunca dentro de OTRA crisis del mismo fichero (las 🟩 absz (🔹) llegan a ir separadas por ~20 s): el contexto
      se corta donde acaba la anterior o empieza la siguiente. Así ningún segundo de otra crisis se cuela como fondo.
El tramo guarda dónde está la crisis dentro de él (crisis_desde_s, crisis_hasta_s): el contexto NO es crisis.
"""

import numpy as np
import pandas as pd

CONTEXTO_S = 12


def tramos_con_contexto(crisis, todas, duracion_fichero, contexto_s=CONTEXTO_S):
    """Inicio y fin del tramo ⚡ de cada crisis, con su contexto.

    Parámetros:
        crisis: las crisis que se quedan (una fila por crisis), con 'file', 'crisis_id', 'start' y 'stop'.
        todas: TODAS las crisis del inventario (también las descartadas), con 'file', 'crisis_id', 'start' y 'stop':
            el contexto no puede pisar ninguna.
        duracion_fichero: Serie {fichero: duración en s}.
    Devuelve:
        DataFrame con el índice de `crisis` y las columnas 'inicio_s', 'fin_s' (el tramo, en segundos del fichero),
        'crisis_desde_s' y 'crisis_hasta_s' (dónde está la crisis DENTRO del tramo).
    Ejemplo: crisis de 100 a 106 s, la anterior acaba en 95 s y no hay siguiente -> tramo de 95 a 118 s,
        crisis del segundo 5 al 11 del tramo (contexto: 5 s antes, 12 s después).
    """
    filas = {}
    por_fichero = {f: g for f, g in todas.groupby('file')}
    for idx, c in crisis.iterrows():
        otras = por_fichero[c.file]
        otras = otras[otras.crisis_id != c.crisis_id]
        anteriores = otras.stop[otras.stop <= c.start]
        siguientes = otras.start[otras.start >= c.stop]
        inicio = max(0.0, c.start - contexto_s, anteriores.max() if len(anteriores) else 0.0)
        fin = min(float(duracion_fichero[c.file]), c.stop + contexto_s, siguientes.min() if len(siguientes) else np.inf)
        inicio, fin = min(inicio, c.start), max(fin, c.stop)       # si dos crisis se solapan, el tramo es la crisis
        filas[idx] = {'inicio_s': round(inicio, 2), 'fin_s': round(fin, 2),
                      'crisis_desde_s': round(c.start - inicio, 2), 'crisis_hasta_s': round(c.stop - inicio, 2)}
    return pd.DataFrame.from_dict(filas, orient='index')


def segundos_crisis(tramos):
    """Segundos de crisis de cada tramo: los de la crisis en los ⚡ (sin el contexto) y 0 en el 💤."""
    es_ictal = tramos.clase.eq('ictal').to_numpy()
    crisis = (tramos.crisis_hasta_s - tramos.crisis_desde_s).to_numpy(dtype=float) if 'crisis_desde_s' in tramos \
        else tramos.duracion_s.to_numpy(dtype=float)
    return np.where(es_ictal, crisis, 0.0)
