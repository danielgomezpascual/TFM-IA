"""
F04.00.TUSZ · La prueba de la entrada en la detección (🏥 TUSZ): el mismo XGBoost general con cada receta.

Motivo para cambiar: que cambie cómo se examina una receta o cómo se decide si gana.

En sencillo, para cada receta:
    1. Por turnos (los 5 pliegues de F02.03.TUSZ): se aprende con 4 pliegues de 🔵 train + 🟡 dev y se pone nota al 5.º
       (deteccion/conjuntos.py y deteccion/modelo_general.py, como F04.02.TUSZ). 🟢 eval no se toca.
    2. Las cifras de todos los pliegues juntos: AUC (todas las crisis y solo las ausencias) y, en un mismo punto de
       trabajo (el umbral que deja pasar el 1 % de los clips 💤), qué parte de las crisis y de las ausencias se ven.
    3. Cada receta frente a A, sorteando PACIENTES (por parejas): ¿la diferencia es clara o puede ser casualidad?

Para ir rápido se usa una parte del 💤 de cada paciente (la misma en todas las recetas). Los pesos se recalculan
en cada paciente para que ⚡ y 💤 pesen lo mismo (como F02.06.TUSZ, pero con la muestra).
"""

import numpy as np
import pandas as pd

from tfm_comun.pruebas_entrada.parametros import (BAJADA_MAXIMA_AUSENCIAS, ESPECIFICIDAD_PUNTO, SEMILLA,
                                                         SUBIDA_AUC_DETECCION, TIPO_AUSENCIAS, VECES_INTERVALO)
from tfm_comun.deteccion.conjuntos import conjunto, pliegues
from tfm_comun.deteccion.metricas import auc
from tfm_comun.deteccion.modelo_general import entrenar, etiquetas, puntuar, tabla_notas


def muestra_calma(reparto, max_por_paciente, semilla=SEMILLA):
    """El reparto con todos los ⚡ y, de cada paciente, como mucho max_por_paciente clips 💤 (sorteo fijo). None = todo."""
    if not max_por_paciente:
        return reparto
    calma = reparto.loc[reparto.clase == 'interictal', ['patient', 'id_clip']].drop_duplicates('id_clip')
    elegidos = (calma.sample(frac=1, random_state=semilla).groupby('patient').head(max_por_paciente).id_clip)
    return reparto[(reparto.clase != 'interictal') | reparto.id_clip.isin(set(elegidos))].reset_index(drop=True)


def pesos_por_paciente(filas):
    """En cada paciente, ⚡ y 💤 suman lo mismo; todos los pacientes pesan igual; media 1."""
    n = filas.groupby(['patient', 'clase']).id_clip.transform('size').to_numpy(float)
    peso = 1 / n
    return peso * len(peso) / peso.sum()


def examen_pliegues(reparto, medidas, posicion, ajustes, progreso=None):
    """Las notas de todos los clips de 🔵 train + 🟡 dev, cada una puesta por un modelo que no vio a su paciente."""
    notas = []
    lista = pliegues(reparto)
    for k in (lista if progreso is None else progreso(lista, desc='pliegues', leave=False)):
        entreno, examinar = conjunto(reparto, f'pliegue_{k}')
        x = np.asarray(medidas[posicion.loc[entreno.id_clip].to_numpy()], dtype=np.float32)
        modelo = entrenar(x, etiquetas(entreno), pesos_por_paciente(entreno), ajustes)
        nota = puntuar(modelo, np.asarray(medidas[posicion.loc[examinar.id_clip].to_numpy()], dtype=np.float32))
        notas.append(tabla_notas(examinar.assign(pliegue=k), nota, f'pliegue_{k}'))
    return pd.concat(notas, ignore_index=True)


def _solo_ausencias(notas):
    """Los clips de ausencia (⚡ de tipo absz) y todos los 💤: para la AUC de las ausencias."""
    return notas[(notas.clase == 'interictal') | (notas.tipo == TIPO_AUSENCIAS)]


def cifras(notas, especificidad=ESPECIFICIDAD_PUNTO):
    """Las cifras de una receta (una fila). El punto de trabajo es el mismo para todas: el 1 % de los 💤 pasa."""
    y = (notas.clase == 'ictal').to_numpy()
    umbral = float(np.quantile(notas.nota[~y], especificidad))
    arriba = notas.nota.to_numpy() >= umbral
    ictal = notas[y].assign(arriba=arriba[y])
    vistas = ictal.groupby('crisis_id').agg(arriba=('arriba', 'any'), tipo=('tipo', 'first'))
    ausencias = vistas[vistas.tipo == TIPO_AUSENCIAS]
    a = _solo_ausencias(notas)
    return {'pacientes': notas.patient.nunique(), 'crisis': len(vistas), 'ausencias': len(ausencias),
            'AUC': auc(notas.nota, y), 'AUC ausencias': auc(a.nota, a.clase == 'ictal'),
            'umbral (1 % de 💤)': umbral, 'clips ⚡ que pasan': float(arriba[y].mean()),
            'crisis vistas': float(vistas.arriba.mean()),
            'ausencias vistas': float(ausencias.arriba.mean()) if len(ausencias) else np.nan}


def diferencia_auc(notas_a, notas_b, solo_ausencias=False, veces=VECES_INTERVALO, semilla=SEMILLA, nivel=0.95):
    """Cuánto sube la AUC de a frente a b, con intervalo sorteando pacientes (los mismos para las dos: por parejas).

    Devuelve (diferencia, desde, hasta). Si 'desde' > 0, a gana a b con claridad.
    """
    a = notas_a.sort_values('id_clip').reset_index(drop=True)
    b = notas_b.sort_values('id_clip').reset_index(drop=True)
    assert (a.id_clip.to_numpy() == b.id_clip.to_numpy()).all(), 'Las dos recetas deben tener los mismos clips.'
    if solo_ausencias:
        dentro = ((a.clase == 'interictal') | (a.tipo == TIPO_AUSENCIAS)).to_numpy()
        a, b = a[dentro].reset_index(drop=True), b[dentro].reset_index(drop=True)
    y = (a.clase == 'ictal').to_numpy()
    filas_de = [np.asarray(i) for i in a.groupby('patient').indices.values()]
    rng = np.random.default_rng(semilla)
    difs = []
    for _ in range(veces):
        idx = np.concatenate([filas_de[i] for i in rng.integers(0, len(filas_de), len(filas_de))])
        difs.append(auc(a.nota.to_numpy()[idx], y[idx]) - auc(b.nota.to_numpy()[idx], y[idx]))
    q = (1 - nivel) / 2
    return auc(a.nota, y) - auc(b.nota, y), float(np.nanquantile(difs, q)), float(np.nanquantile(difs, 1 - q))


def comparar_con_base(notas, notas_base):
    """Una receta frente a A: diferencias de AUC (todas y ausencias) con su intervalo, y si gana según el listón.

    Gana si el intervalo de la diferencia de AUC queda entero por encima de 0, sube al menos SUBIDA_AUC_DETECCION y la
    AUC de las ausencias no baja más de BAJADA_MAXIMA_AUSENCIAS.
    """
    d, desde, hasta = diferencia_auc(notas, notas_base)
    da, desde_a, hasta_a = diferencia_auc(notas, notas_base, solo_ausencias=True)
    gana = desde > 0 and d >= SUBIDA_AUC_DETECCION and da >= -BAJADA_MAXIMA_AUSENCIAS
    return {'cambio de AUC': d, 'AUC desde': desde, 'AUC hasta': hasta,
            'cambio de AUC ausencias': da, 'ausencias desde': desde_a, 'ausencias hasta': hasta_a, 'gana': bool(gana)}
