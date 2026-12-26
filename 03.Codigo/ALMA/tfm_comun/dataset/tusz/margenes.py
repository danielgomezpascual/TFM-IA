"""
Márgenes alrededor de cada crisis: cuánto hay que alejarse de ella para que el EEG cuente como 💤 interictal.

Motivo para cambiar: que cambie el margen de algún tipo de crisis.

En sencillo: antes y después de una crisis el EEG puede estar "revuelto" (se acerca la crisis o se está recuperando),
así que esa zona no se usa como señal normal. Cuánto se aparta depende del tipo:
    - Por defecto, 5 min antes y 5 min después: una crisis focal o tónico-clónica deja el cerebro cambiado un rato.
    - 🟩 absz (🔹): 1 min. Una ausencia dura segundos, empieza y acaba de golpe y casi no deja nada después (lo dijo
      la revisión del neurólogo, 2026-12-10). Con 5 min, los pacientes con muchas ausencias casi no tenían 💤 propio:
      7 de los 13 se quedaban con menos de 15 min (F00.01.TUSZ, §7).
Cambio decidido el 2026-12-10, antes de mirar ningún resultado de detección con él (plan "crisis débiles y cortas").
Lo usan F02.01.TUSZ (qué es 💤) y F02.03.TUSZ (las zonas dudosas junto a crisis de otro fichero).
"""

import numpy as np

MARGEN_POR_DEFECTO_S = 5 * 60
MARGEN_POR_TIPO_S = {'absz': 60}


def margen_s(tipo):
    """Margen (s) antes y después de una crisis de ese tipo."""
    return MARGEN_POR_TIPO_S.get(tipo, MARGEN_POR_DEFECTO_S)


def margenes_s(tipos):
    """Margen (s) de cada crisis de una lista o columna de tipos: array float."""
    return np.array([margen_s(t) for t in tipos], dtype=float)


def tabla_margenes():
    """{tipo: margen} de los tipos con margen propio, y el de por defecto (para guardarlo en la configuración)."""
    return {'por_defecto': MARGEN_POR_DEFECTO_S, **MARGEN_POR_TIPO_S}
