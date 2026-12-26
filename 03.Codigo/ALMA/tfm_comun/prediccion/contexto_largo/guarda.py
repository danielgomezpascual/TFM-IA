"""
Quitar del estudio de cada ronda los clips cuyo contexto pisa el examen.

Motivo para cambiar: que cambie la separación entre examen y estudio.

En sencillo: un clip de estudio que empieza 20 min después del examen llevaría, en su última hora, minutos del examen. Sería
estudiar con apuntes copiados del examen. Se quitan los que empiezan a menos de GUARDA_MIN + 1 min (por el redondeo a minutos) del final de cualquier clip del
examen que esté ANTES. Al revés no hay problema: que el examen mire hacia atrás es lo que pasaría en la vida real.
"""

import numpy as np

from tfm_comun.prediccion.contexto_largo.parametros import GUARDA_MIN


def con_guarda(reparto, guarda_min=GUARDA_MIN):
    """El reparto con 'entrenar' = False en los clips que pisan el examen, y los pesos de cada clase como estaban.

    reparto: un solo esquema, con 't_s' (segundo del niño en que empieza el clip). Devuelve (reparto, clips quitados).
    """
    r = reparto.copy()
    entrena = (r.entrenar & (r.peso_entreno > 0)).to_numpy()
    quitar = np.zeros(len(r), dtype=bool)
    t, fin = r.t_s.to_numpy(float), (r.t_s + r.segundos_validos).to_numpy(float)
    examina = (r.papel.eq('examen') & r.usar).to_numpy()
    for filas in r.groupby(['patient', 'ronda']).indices.values():
        fines = np.sort(fin[filas[examina[filas]]])
        estudio = filas[entrena[filas]]
        k = np.searchsorted(fines, t[estudio] + 1e-3, side='right')
        cerca = k > 0
        cerca[cerca] = t[estudio][cerca] - fines[k[cerca] - 1] < 60 * (guarda_min + 1) - 1e-3
        quitar[estudio[cerca]] = True
    clave = [r.patient, r.ronda, r.clase]
    antes = r.peso_entreno.where(entrena, 0).groupby(clave).transform('sum')
    r.loc[quitar, 'entrenar'] = False
    r.loc[quitar, 'peso_entreno'] = 0.0
    despues = r.peso_entreno.where(entrena & ~quitar, 0).groupby(clave).transform('sum')
    quedan = entrena & ~quitar
    r.loc[quedan, 'peso_entreno'] = (r.peso_entreno * antes / despues)[quedan]
    return r, int(quitar.sum())
