"""Comparar dos versiones con las MISMAS falsas alarmas y ver si la mejora depende de un solo paciente.

Motivo para cambiar: que cambie cómo se decide si unas medidas nuevas se quedan (regla del debate, 2026-12-17).
"""

import numpy as np

from tfm_comun.deteccion.continuo.turnos import elegir_por_turnos
from tfm_comun.deteccion.ritmo import parametros as P


def falsas_por_turnos(tabla, turnos):
    """Falsas / 24 h de los 5 turnos juntos, leídas de la rejilla."""
    falsas = horas = 0.0
    for k, r in turnos.items():
        t = tabla[(tabla.pliegue == k) & np.logical_and.reduce([np.isclose(tabla[c], r[c]) for c in ('umbral', 'seguidos', 'sube', 'baja')])]
        assert len(t) == 1
        falsas, horas = falsas + float(t.falsas.iloc[0]), horas + float(t.horas.iloc[0])
    return 24 * falsas / horas


def igualar_falsas(tabla, objetivo, maximo):
    """El límite de P.LIMITES cuyas falsas quedan más cerca del objetivo, sin pasar de objetivo + MISMAS_FALSAS ni de maximo.

    Solo mira las falsas, nunca cuántas crisis avisa: así no se elige el límite que más conviene.
    Devuelve: (reglas de cada turno, límite usado, falsas / 24 h).
    """
    opciones = []
    for limite in P.LIMITES:
        try:
            turnos = elegir_por_turnos(tabla, limite)
        except AssertionError:                       # ninguna regla da tan pocas falsas: ese límite no sirve
            continue
        opciones.append((limite, turnos, falsas_por_turnos(tabla, turnos)))
    assert opciones, f'Ninguna regla da ≤ {max(P.LIMITES)} falsas / 24 h.'
    valen = [o for o in opciones if o[2] <= min(objetivo + P.MISMAS_FALSAS, maximo) + 1e-9]
    limite, turnos, f = min(valen, key=lambda o: (abs(o[2] - objetivo), o[0])) if valen else min(opciones, key=lambda o: o[2])
    return turnos, limite, f                         # si ninguna vale, la de menos falsas: la condición e) lo dirá


def cambio_focal(antes, ahora, episodios, veces=4000, semilla=0):
    """El cambio en episodios focales avisados (puntos de 0 a 1), con su intervalo del 95 % y quitando a cada paciente."""
    es = (episodios.grupo == 'focal').to_numpy()
    d = (np.asarray(ahora, float) - np.asarray(antes, float))[es]
    pacientes, i = np.unique(episodios.patient.to_numpy()[es], return_inverse=True)
    suma, n = np.bincount(i, d, len(pacientes)), np.bincount(i, minlength=len(pacientes))
    rng = np.random.default_rng(semilla)
    s = rng.integers(0, len(pacientes), (veces, len(pacientes)))
    m = suma[s].sum(1) / n[s].sum(1)
    sin_uno = (suma.sum() - suma) / (n.sum() - n)
    return {'diferencia': float(d.mean()), 'desde': float(np.quantile(m, .025)), 'hasta': float(np.quantile(m, .975)),
            'quitando al que más pesa': float(sin_uno.min()), 'paciente': str(pacientes[np.argmin(sin_uno)]),
            'media por paciente': float((suma / n).mean()), 'mejoran': int((suma > 1e-9).sum()), 'empeoran': int((suma < -1e-9).sum())}
