"""La regla de F05.18.TUSZ: cuándo el especialista en ausencias entra en el modelo de clasificación.

Motivo para cambiar: que cambie cuándo se acepta.

Fijada el 2026-12-20, ANTES de entrenar. La idea nace de ver por qué falla el modelo en 🟢 eval (hay que contarlo en la memoria);
aquí se decide solo con 🔵 train y 🟡 dev. Se acepta si se cumplen las cuatro (F1 macro, intervalo del 95 % por pacientes):
    a) crisis flojas: mejora y el intervalo queda por encima de 0
    b) clip del inicio: no baja más de MAX_BAJADA
    c) clips desplazados: no baja más de MAX_BAJADA
    d) clip del inicio: no pierde más de MAX_PERDIDAS ausencias
"""

import pandas as pd

from tfm_comun.clasificacion.metricas import diferencia

MAX_BAJADA, MAX_PERDIDAS = 0.01, 3


def ausencias(n):
    """(acertadas, falsas)."""
    return int((n.acierto & (n.clase_tang == 'AB')).sum()), int(((n.prediccion == 'AB') & (n.clase_tang != 'AB')).sum())


def juzgar_ritmo(nuevo, antes):
    """(tabla, se_acepta, {examen: (diferencia, desde, hasta)}). nuevo y antes: {'inicio', 'desplazados', 'flojas': notas}."""
    def texto(d):
        return '{:+.3f} [{:+.3f}, {:+.3f}]'.format(*d).replace(',', ';').replace('.', ',').replace(';', ',')
    d = {e: diferencia(nuevo[e], antes[e]) for e in ('flojas', 'inicio', 'desplazados')}
    perdidas = ausencias(antes['inicio'])[0] - ausencias(nuevo['inicio'])[0]
    t = pd.DataFrame([('a) mejora con las crisis flojas', texto(d['flojas']), d['flojas'][1] > 0),
                      ('b) con el clip del inicio, no baja más de 0,01', texto(d['inicio']), d['inicio'][0] >= -MAX_BAJADA),
                      ('c) con los desplazados, tampoco', texto(d['desplazados']), d['desplazados'][0] >= -MAX_BAJADA),
                      (f'd) no pierde más de {MAX_PERDIDAS} ausencias', f'{-perdidas:+d}', perdidas <= MAX_PERDIDAS)],
                     columns=['condición', 'resultado', 'cumple']).set_index('condición')
    t['cumple'] = t.cumple.astype(bool)
    return t, bool(t.cumple.all()), d
