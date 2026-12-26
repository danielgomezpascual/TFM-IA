"""La regla de F05.15.TUSZ (crisis débiles): última prueba de la segunda ronda de mejoras de la clasificación.

Motivo para cambiar: que cambie cuándo se acepta el modelo que aprende con crisis débiles.

Fijada el 2026-12-20, ANTES de entrenar. Hay que declarar en la memoria que la idea nació de ver el fallo en 🟢 eval (las
49 ausencias de aaaaafcf), y que por eso la regla es distinta de la de F05.14: aquí no se busca subir la nota media, sino
no hundirse con las crisis débiles SIN estropear las demás. 🟢 eval no interviene. Se acepta si se cumplen las cinco:
    a) crisis debilitadas (examen fabricado): sube la F1 macro y el intervalo queda por encima de 0
    b) crisis flojas de verdad (el tercio que menos destaca): la F1 macro no baja
    c) todas las crisis: la media F1 CF-GN no baja más de MAX_BAJADA
    d) todas las crisis: no se pierden más de MAX_AUSENCIAS_PERDIDAS ausencias (regla_mejora.py)
    e) clips desplazados: la media F1 CF-GN no empeora con claridad (el intervalo no queda entero por debajo de 0)
Intervalos por pacientes, del 98,75 % (segunda_ronda.py).
"""

import numpy as np
import pandas as pd

from tfm_comun.clasificacion import regla_mejora as REGLA
from tfm_comun.clasificacion.clases import clases_de_notas
from tfm_comun.clasificacion.juzgar_mejora import ausencias_acertadas, diferencia
from tfm_comun.clasificacion.segunda_ronda import NIVEL_INTERVALO_RONDA_2

MAX_BAJADA = 0.01


def f1_macro(notas):
    """La media de la F1 de las tres clases. Una clase sin crisis en el examen y que nadie dice no cuenta."""
    return float(_macro(_tabla(notas).sum(0)))


def _tabla(notas):
    codigo = {c: i for i, c in enumerate(clases_de_notas(notas))}
    quien, pacientes = pd.factorize(notas.patient, sort=True)
    t = np.zeros((len(pacientes), len(codigo), len(codigo)))
    np.add.at(t, (quien, notas.clase_tang.map(codigo), notas.prediccion.map(codigo)), 1)
    return t


def _macro(t):
    total = t.sum(-1) + t.sum(-2)
    f1 = np.divide(2 * np.diagonal(t, axis1=-2, axis2=-1), total, out=np.full(total.shape, np.nan), where=total > 0)
    return np.nanmean(f1, axis=-1)


def diferencia_macro(nuevo, antes, nivel=NIVEL_INTERVALO_RONDA_2, veces=10_000, semilla=42):
    """(diferencia, desde, hasta) de la F1 macro, sorteando los mismos pacientes para los dos."""
    nuevo, antes = (n.sort_values('crisis_id').reset_index(drop=True) for n in (nuevo, antes))
    assert nuevo.crisis_id.equals(antes.crisis_id) and nuevo.clase_tang.equals(antes.clase_tang), 'No son las mismas crisis.'
    a, b = _tabla(nuevo), _tabla(antes)
    sorteo = np.random.default_rng(semilla).multinomial(len(a), np.full(len(a), 1 / len(a)), size=veces)
    d = _macro(np.tensordot(sorteo, a, axes=1)) - _macro(np.tensordot(sorteo, b, axes=1))
    cola = (1 - nivel) / 2
    return float(_macro(a.sum(0)) - _macro(b.sum(0))), float(np.nanquantile(d, cola)), float(np.nanquantile(d, 1 - cola))


def juzgar_debiles(nuevo, antes):
    """(tabla de condiciones, se_acepta). nuevo y antes: {'inicio', 'desplazados', 'debilitadas', 'flojas': notas}."""
    def texto(v):
        return f'{v:+.3f}'.replace('.', ',')

    def con_rango(d):
        return f'{texto(d[0])} [{texto(d[1])}, {texto(d[2])}]'
    debil, floja = diferencia_macro(nuevo['debilitadas'], antes['debilitadas']), diferencia_macro(nuevo['flojas'], antes['flojas'])
    todas, desplazadas = (diferencia(nuevo[c], antes[c], NIVEL_INTERVALO_RONDA_2) for c in ('inicio', 'desplazados'))
    perdidas = ausencias_acertadas(antes['inicio']) - ausencias_acertadas(nuevo['inicio'])
    filas = [
        ('a) mejora con las crisis debilitadas (F1 macro)', con_rango(debil), debil[1] > 0),
        ('b) no baja con las crisis flojas de verdad (F1 macro)', con_rango(floja), floja[0] >= 0),
        (f'c) con todas, no baja más de {texto(-MAX_BAJADA)[1:]} (media F1 CF-GN)', con_rango(todas), todas[0] >= -MAX_BAJADA),
        (f'd) con todas, no pierde más de {REGLA.MAX_AUSENCIAS_PERDIDAS} ausencias',
         f'pierde {perdidas}' if perdidas > 0 else f'gana {-perdidas}' if perdidas < 0 else 'las mismas', perdidas <= REGLA.MAX_AUSENCIAS_PERDIDAS),
        ('e) no empeora con los clips desplazados (media F1 CF-GN)', con_rango(desplazadas), desplazadas[2] >= 0),
    ]
    tabla = pd.DataFrame(filas, columns=['condición', 'resultado', 'cumple']).set_index('condición')
    tabla['cumple'] = tabla.cumple.astype(bool)
    return tabla, bool(tabla.cumple.all())
