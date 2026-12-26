"""Aplicar la regla de mejora de la Fase 5 (regla_mejora.py): ¿el modelo nuevo gana al de partida?

Motivo para cambiar: que cambie cómo se comprueba la regla (los valores están en regla_mejora.py).

Se compara por parejas: las mismas crisis y, en cada sorteo, los mismos pacientes para los dos modelos. Así da igual si en
un sorteo tocan pacientes fáciles o difíciles: les tocan a los dos.
"""

import numpy as np
import pandas as pd

from tfm_comun.clasificacion import regla_mejora as REGLA
from tfm_comun.clasificacion.clases import clases_de_notas

VECES = 10_000          # sorteos de pacientes
SEMILLA = 42


def _tablas_por_paciente(notas):
    """(pacientes, clases reales, clases dichas): cuántas crisis de cada paciente caen en cada casilla."""
    codigo = {c: i for i, c in enumerate(clases_de_notas(notas))}
    quien, pacientes = pd.factorize(notas.patient, sort=True)
    tablas = np.zeros((len(pacientes), len(codigo), len(codigo)))
    np.add.at(tablas, (quien, notas.clase_tang.map(codigo), notas.prediccion.map(codigo)), 1)
    return tablas, [codigo[c] for c in REGLA.CLASES_QUE_DECIDEN]


def _media_f1(tablas, deciden):
    """Media de la F1 de las clases que deciden, a partir de tablas (..., real, dicha)."""
    aciertos = np.diagonal(tablas, axis1=-2, axis2=-1)
    total = tablas.sum(-1) + tablas.sum(-2)
    return np.divide(2 * aciertos, total, out=np.zeros_like(aciertos), where=total > 0)[..., deciden].mean(-1)


def diferencia(nuevo, partida, nivel=REGLA.NIVEL_INTERVALO, veces=VECES, semilla=SEMILLA):
    """(diferencia, desde, hasta) de la media F1 CF-GN: nuevo - partida, sorteando pacientes."""
    nuevo, partida = (n.sort_values('crisis_id').reset_index(drop=True) for n in (nuevo, partida))
    assert nuevo.crisis_id.equals(partida.crisis_id) and nuevo.clase_tang.equals(partida.clase_tang), \
        'Los dos modelos deben tener las mismas crisis, con la misma clase real.'
    (a, deciden), (b, _) = _tablas_por_paciente(nuevo), _tablas_por_paciente(partida)
    veces_que_sale = np.random.default_rng(semilla).multinomial(len(a), np.full(len(a), 1 / len(a)), size=veces)
    d = (_media_f1(np.tensordot(veces_que_sale, a, axes=1), deciden)
         - _media_f1(np.tensordot(veces_que_sale, b, axes=1), deciden))
    cola = (1 - nivel) / 2
    return (float(_media_f1(a.sum(0), deciden) - _media_f1(b.sum(0), deciden)),
            float(np.quantile(d, cola)), float(np.quantile(d, 1 - cola)))


def ausencias_acertadas(notas):
    return int(notas.acierto[notas.clase_tang == 'AB'].sum())


def juzgar(nuevo_inicio, partida_inicio, nuevo_desplazados, partida_desplazados):
    """La regla completa: (tabla de condiciones, se_acepta). Una fila por condición, con su cifra y si se cumple."""
    d, desde, hasta = diferencia(nuevo_inicio, partida_inicio)
    dd, desde_d, hasta_d = diferencia(nuevo_desplazados, partida_desplazados)
    perdidas = ausencias_acertadas(partida_inicio) - ausencias_acertadas(nuevo_inicio)

    def texto(v):
        return f'{v:+.3f}'.replace('.', ',')
    filas = [
        (f'a) sube al menos {texto(REGLA.MEJORA_MINIMA)}', texto(d), d >= REGLA.MEJORA_MINIMA),
        ('b) no es suerte (intervalo por encima de 0)', f'[{texto(desde)}, {texto(hasta)}]', desde > 0),
        (f'c) no pierde más de {REGLA.MAX_AUSENCIAS_PERDIDAS} ausencias',
         f'pierde {perdidas}' if perdidas > 0 else f'gana {-perdidas}' if perdidas < 0 else 'las mismas',
         perdidas <= REGLA.MAX_AUSENCIAS_PERDIDAS),
        ('d) no empeora con los clips desplazados', f'{texto(dd)} [{texto(desde_d)}, {texto(hasta_d)}]', hasta_d >= 0),
    ]
    tabla = pd.DataFrame(filas, columns=['condición', 'resultado', 'cumple']).set_index('condición')
    tabla['cumple'] = tabla.cumple.astype(bool)
    return tabla, bool(tabla.cumple.all())
