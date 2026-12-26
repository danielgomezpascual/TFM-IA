"""
Qué crisis se pueden estudiar para examinar cada una.

Motivo para cambiar: que cambie qué crisis se consideran vecinas o cómo se elige la gemela.

El examen justo quitaba del estudio la calma de las horas de alrededor, pero dejaba los ⏳ de otras crisis de esas mismas horas. El modelo estudiaba
"esta tarde = ⏳" y nunca "esta tarde = calma": podía acertar por la tarde, sin fijarse en la crisis.
"""

import numpy as np
import pandas as pd

from tfm_comun.prediccion.cortafuegos import parametros as P


def _horas_entre(suyo, otras):
    """Horas entre el ⏳ del examen y el de cada una de las otras crisis (0 si se tocan). otras: tabla con t_s y crisis_id."""
    lim = otras.groupby('crisis_id').t_s.agg(['min', 'max'])
    return np.maximum(np.maximum(lim['min'] - suyo.max(), suyo.min() - lim['max']), 0) / 3600


def _con_estas_crisis(r, crisis):
    """El reparto de una ronda, estudiando solo los ⏳ de esas crisis. Las dos clases vuelven a pesar lo mismo."""
    e = r[r.entrenar & ((r.clase != 'preictal') | r.crisis_id.isin(crisis))]
    pre = e.clase == 'preictal'
    peso = pre.map({True: len(e) / 2 / max(pre.sum(), 1), False: len(e) / 2 / max((~pre).sum(), 1)})
    return pd.concat([r[r.usar], e.assign(peso_entreno=peso)])


def sin_vecinas(reparto):
    """Los dos exámenes, con las mismas crisis, los mismos minutos y el mismo número de crisis de estudio.

    corta : estudia las crisis a DISTANCIA_H o más de la del examen.
    gemela: estudia el mismo número de crisis, pero las MÁS CERCANAS. Si 'corta' saca menos nota, no es por tener menos para estudiar.
    Una crisis sale del examen si no le queda ninguna lejana. Si no tiene vecinas, las dos versiones son la misma que en F03.21.CHB.
    Devuelve ({versión: reparto}, tabla con una fila por crisis).
    """
    partes, filas = {v: [] for v in P.VERSIONES}, []
    for (nino, ronda), r in reparto.groupby(['patient', 'ronda'], sort=False):
        pre = r[r.clase == 'preictal']
        horas = _horas_entre(pre.t_s[pre.usar], pre[pre.entrenar])
        lejanas = horas.index[horas >= P.DISTANCIA_H]
        fila = {'patient': nino, 'ronda': ronda, 'otras_crisis': len(horas), 'vecinas': len(horas) - len(lejanas), 'quedan': len(lejanas), 'horas_a_la_mas_cercana': horas.min()}
        fila['entra'] = fila['quedan'] > 0
        fila['cambia'] = fila['entra'] and fila['vecinas'] > 0
        filas.append(fila)
        if fila['entra']:
            partes['corta'].append(_con_estas_crisis(r, lejanas))
            partes['gemela'].append(_con_estas_crisis(r, horas.nsmallest(len(lejanas)).index))
    return {v: pd.concat(p, ignore_index=True) for v, p in partes.items()}, pd.DataFrame(filas).set_index(['patient', 'ronda'])


def cercania(notas, reparto):
    """El control de la pista: más nota cuanto más cerca esté un ⏳ de los que se estudian. No ve el EEG ni aprende nada."""
    estudiados = reparto[reparto.entrenar & (reparto.clase == 'preictal')].groupby(['patient', 'ronda']).t_s
    nota = pd.Series(0.0, index=notas.index)
    for clave, g in notas.groupby(['patient', 'ronda']):
        o, t = np.sort(estudiados.get_group(clave).to_numpy(float)), g.t_s.to_numpy(float)
        k = np.searchsorted(o, t)
        horas = np.minimum(np.abs(t - o[np.clip(k, 0, len(o) - 1)]), np.abs(t - o[np.clip(k - 1, 0, len(o) - 1)])) / 3600
        nota[g.index] = 1 / (1 + horas)
    return notas.assign(nota=nota)
