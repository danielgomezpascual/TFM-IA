"""
El estudio con mucha más calma (modelo B), pero solo con lo que ya había pasado cuando empieza el examen.

Motivo para cambiar: que cambie qué calma del pasado se estudia.
"""

import pandas as pd

from tfm_comun.prediccion.cierre import parametros as P


def reparto_truong_pasado(pasado, todo, separacion_min=P.SEPARACION_MIN):
    """El reparto 'solo_pasado' con la calma de estudio cambiada por TODA la calma anterior a su examen.

    pasado, todo: los repartos 'solo_pasado' y 'deja_una_fuera', con 't_s'. Mismo examen y mismos ⏳ de estudio.
    """
    calma = todo[(todo.papel == 'examen') & todo.usar & (todo.clase == 'interictal')].drop_duplicates('id_clip')
    empieza = pasado[(pasado.papel == 'examen') & pasado.usar].groupby(['patient', 'ronda']).t_s.min()
    nuevas = []
    for (nino, ronda), pre in pasado[pasado.entrenar & (pasado.peso_entreno > 0) & (pasado.clase == 'preictal')].groupby(['patient', 'ronda']):
        c = calma[(calma.patient == nino) & (calma.t_s + calma.segundos_validos <= empieza[(nino, ronda)] - 60 * separacion_min)]
        nuevas.append(c.assign(esquema=pre.esquema.iloc[0], ronda=ronda, papel='estudio', usar=False, entrenar=True,
                               segundos_entreno=c.segundos_validos, peso_entreno=pre.peso_entreno.sum() / max(len(c), 1)))
    quitar = pasado.papel.ne('examen') & pasado.clase.eq('interictal')
    return pd.concat([pasado[~quitar], *nuevas], ignore_index=True)
