"""
Elegir la regla de la alarma POR TURNOS en los pliegues (F04.14.TUSZ, 2026-12-16).

Motivo para cambiar: que cambie con qué pacientes se elige la regla o cómo se puntúa al elegirla.

En sencillo: hay 5 grupos de pacientes (pliegues). En cada turno se elige la regla con 4 grupos y se examina en el 5.º,
que no ha opinado. Al acabar los 5 turnos, todos los pacientes se han examinado con una regla que no eligieron ellos.
Es como cinco jurados: ninguno puntúa a su propio equipo.

    contar_pliegue()    -> lo que hace falta guardar de una regla en un pliegue (crisis avisadas por grupo y falsas).
    elegir_regla()      -> la mejor regla juntando unos pliegues, con un límite de falsas alarmas.
    elegir_por_turnos() -> la regla de cada turno: {pliegue examinado: regla}.
"""

import numpy as np

from tfm_comun.deteccion.continuo.parametros import GRUPOS_EQUILIBRIO, HORAS_DIA

CLAVES = ['umbral', 'seguidos', 'sube', 'baja']


def contar_pliegue(cifras, por_crisis, crisis, horas):
    """Una fila para la rejilla: lo que se puede SUMAR entre pliegues (no los porcentajes). por_crisis: de medir()."""
    avisada = crisis.crisis_id.map(por_crisis.set_index('crisis_id').detectada).to_numpy(bool)
    fila = {'horas': horas, 'falsas': cifras['falsas'], 'crisis': len(crisis), 'avisadas': int(avisada.sum())}
    for g in GRUPOS_EQUILIBRIO:
        de_g = (crisis.grupo == g).to_numpy()
        fila[f'crisis_{g}'], fila[f'avisadas_{g}'] = int(de_g.sum()), int(avisada[de_g].sum())
    return fila


def elegir_regla(rejilla, pliegues, limite_falsas_24h):
    """La regla con más sensibilidad equilibrada en esos pliegues juntos, con como mucho limite_falsas_24h.

    rejilla: una fila por regla (CLAVES) y pliegue, con las columnas de contar_pliegue().
    Empate -> más crisis en total -> menos falsas alarmas. Devuelve un dict con CLAVES y sus cifras al elegirla.
    """
    t = rejilla[rejilla.pliegue.isin(list(pliegues))].drop(columns='pliegue').groupby(CLAVES, as_index=False).sum()
    t['falsas_24h'] = t.falsas / t.horas * HORAS_DIA
    t['equilibrada'] = np.mean([t[f'avisadas_{g}'] / t[f'crisis_{g}'] for g in GRUPOS_EQUILIBRIO], axis=0)
    validas = t[t.falsas_24h <= limite_falsas_24h]
    assert len(validas), f'Ninguna regla da ≤ {limite_falsas_24h} falsas / 24 h en los pliegues {list(pliegues)}.'
    mejor = validas.sort_values(['equilibrada', 'avisadas', 'falsas_24h'], ascending=[False, False, True]).iloc[0]
    return {k: float(mejor[k]) for k in CLAVES + ['equilibrada', 'falsas_24h']}


def elegir_por_turnos(rejilla, limite_falsas_24h):
    """{pliegue: la regla elegida SIN ese pliegue}."""
    todos = sorted(rejilla.pliegue.unique())
    return {k: elegir_regla(rejilla, [j for j in todos if j != k], limite_falsas_24h) for k in todos}
