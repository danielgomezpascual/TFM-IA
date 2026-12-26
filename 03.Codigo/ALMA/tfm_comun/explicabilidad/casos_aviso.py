"""Qué minutos se explican en la predicción, elegidos con una regla fija (F06.03.CHB).

Motivo para cambiar: que cambie la regla con la que se eligen.

De cada crisis del examen (F03.24.CHB), con las notas que la GRU sacó allí, sin haber estudiado esa crisis:
    avisada        -> el primer minuto en que sonó el aviso, dentro de los 35-5 min de antes de la crisis
    sin aviso      -> si no sonó, el minuto con la nota más alta de esos 30
    falsa alarma   -> el primer aviso que sonó en la calma del examen, si lo hubo
"""

import pandas as pd

from tfm_comun.prediccion.alarmas import alarmas, suavizar_causal

AVISADA, SIN_AVISO, FALSA = 'avisada', 'sin aviso', 'falsa alarma'
AUC_MINIMA = 0.70                  # solo los niños en los que la receta funciona: en los demás se explicaría casi ruido
MIN_BAJADA_TODO = 0.5              # si al taparlo TODO la nota no baja ni medio punto, el minuto no se puede explicar así


def elegir_minutos(notas, minutos, liston, minuto_s=60):
    """Una fila por minuto que se explica. notas: patient, ronda, id_clip, clase, t_s y nota. minutos: id_clip, file e inicio_edf_s."""
    donde, filas = minutos.drop_duplicates('id_clip').set_index('id_clip')[['file', 'inicio_edf_s']], []
    for (nino, ronda), r in notas.groupby(['patient', 'ronda'], sort=True):
        r = r.assign(fin_s=r.t_s + minuto_s).sort_values('fin_s').reset_index(drop=True)
        suena = alarmas(r.fin_s.to_numpy(), suavizar_causal(r.fin_s, r.nota), liston)
        antes = r.clase == 'preictal'
        crisis_s = r.fin_s[antes].max()
        elegidos = [(AVISADA, r[antes & suena].head(1))] if (antes & suena).any() else [(SIN_AVISO, r[antes].nlargest(1, 'nota'))]
        elegidos.append((FALSA, r[~antes & suena].head(1)))
        filas += [{'caso': caso, 'patient': nino, 'ronda': ronda, 'id_clip': f.id_clip, 't_s': f.t_s, 'nota_f0324': f.nota, 'fin_del_preictal_s': crisis_s}
                  for caso, g in elegidos for f in g.itertuples()]
    return pd.DataFrame(filas).join(donde, on='id_clip')
