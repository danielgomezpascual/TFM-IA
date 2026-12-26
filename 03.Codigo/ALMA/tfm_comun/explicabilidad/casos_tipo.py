"""Qué crisis se explican en la clasificación, elegidas con una regla fija (F06.02.TUSZ).

Motivo para cambiar: que cambie la regla con la que se eligen.

De las crisis de 🟢 eval que tienen los 12 s enteros, siempre las primeras por orden de paciente, fichero y hora:
    acierto   -> hasta MAX_ACIERTOS por paciente y tipo
    fallo     -> hasta MAX_FALLOS por paciente y tipo
"""

import numpy as np

ACIERTO, FALLO = 'acierto', 'fallo'
MAX_ACIERTOS, MAX_FALLOS = 2, 1
MIN_BAJADA_TODO = 0.5              # si al taparlo TODO la nota no baja ni medio punto, la crisis no se puede explicar así
COLUMNAS = ['caso', 'patient', 'file', 'crisis_id', 'tipo', 'es', 'dice', 'inicio_s', 'fin_s', 'prob_CF', 'prob_GN', 'prob_AB']


def elegir_crisis(respuestas, crisis):
    """respuestas: las guardadas por F05.33.TUSZ. crisis: crisis_id, file, inicio_s y fin_s de 🟢 eval."""
    r = respuestas[respuestas.segundos_validos >= 12].copy()
    r['crisis_id'] = r.crisis_id.str.replace(r'_p\d+$', '', regex=True)
    t = r.merge(crisis[['crisis_id', 'file', 'inicio_s', 'fin_s']], on='crisis_id', validate='one_to_one')
    t = t.rename(columns={'clase_tang': 'es', 'prediccion': 'dice'}).sort_values(['patient', 'file', 'inicio_s'])
    t['caso'] = np.where(t.es == t.dice, ACIERTO, FALLO)
    cabe = t.groupby(['caso', 'patient', 'es']).cumcount() < t.caso.map({ACIERTO: MAX_ACIERTOS, FALLO: MAX_FALLOS})
    return t.loc[cabe, COLUMNAS].reset_index(drop=True)
