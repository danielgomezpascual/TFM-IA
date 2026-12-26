"""
Estudiar solo con el pasado: lo que pasaría en la vida real, donde nadie aprende de crisis que todavía no han llegado.

Motivo para cambiar: que cambie qué cuenta como pasado o cuánto pasado hace falta.
"""

import pandas as pd

from tfm_comun.prediccion.cierre_justo import parametros as P


def solo_antes(reparto):
    """El mismo examen, con el estudio recortado a lo que acabó antes de que empiece el ⏳ de cada crisis. Devuelve (reparto, tabla de rondas).

    reparto: el de justo.examen.reparto_vecino(), con 't_s'. Una crisis entra si le quedan MIN_CRISIS_ANTES crisis y MIN_CALMA_ANTES minutos de calma.
    Las dos clases vuelven a pesar lo mismo en cada ronda.
    """
    partes, filas = [], []
    for (nino, ronda), r in reparto.groupby(['patient', 'ronda'], sort=False):
        empieza = r.t_s[r.usar & (r.clase == 'preictal')].min()
        e = r[r.entrenar & (r.t_s + r.segundos_validos <= empieza)]
        pre = e.clase == 'preictal'
        fila = {'patient': nino, 'ronda': ronda, 'crisis_antes': e.crisis_id[pre].nunique(), 'calma_antes': int((~pre).sum())}
        fila['entra'] = bool(fila['crisis_antes'] >= P.MIN_CRISIS_ANTES and fila['calma_antes'] >= P.MIN_CALMA_ANTES)
        filas.append(fila)
        if fila['entra']:
            peso = pre.map({True: len(e) / 2 / pre.sum(), False: len(e) / 2 / (~pre).sum()})
            partes.append(pd.concat([r[r.usar], e.assign(peso_entreno=peso)]))
    rondas = pd.DataFrame(filas).set_index(['patient', 'ronda'])
    return (pd.concat(partes, ignore_index=True) if partes else reparto.iloc[:0]), rondas
