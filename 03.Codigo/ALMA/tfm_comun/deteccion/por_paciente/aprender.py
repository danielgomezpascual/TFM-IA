"""
Los clips con los que se afina el detector de un paciente (sus crisis y su EEG normal) y cuánto pesa cada uno.

Motivo para cambiar: que cambie qué clips enseñan al detector propio o cómo se reparten los pesos.

En sencillo, de las sesiones que el paciente ya ha vivido se cogen:
    ⚡ sus crisis: los clips con al menos MIN_SEGUNDOS_CRISIS de crisis (los bordes son dudosos). Si una crisis es tan
       corta que no tiene ninguno, se usa su clip con más crisis (para no perderla).
    💤 su EEG normal: lejos de las crisis (> MARGEN_CRISIS_S). Primero SUS casi crisis (los que el detector general
       puntuaba alto: de ahí salen sus falsas alarmas) y el resto al azar, hasta MAX_INTERICTAL.
Pesos: entre todos los ⚡ pesan lo mismo que entre todos los 💤 (como en F02.06.TUSZ dentro de cada paciente).
"""

import numpy as np
import pandas as pd

from tfm_comun.deteccion.por_paciente.parametros import (MARGEN_CRISIS_S, MAX_INTERICTAL, MIN_SEGUNDOS_CRISIS,
                                                         NOTA_CASI_PROPIA, SEMILLA_MUESTRA)


def distancia_a_crisis(clips, crisis):
    """Para cada clip, los segundos hasta la crisis más cercana DEL MISMO FICHERO (inf si el fichero no tiene)."""
    distancia = np.full(len(clips), np.inf)
    desde = clips.clip_desde_s.to_numpy(float)
    hasta = desde + clips.segundos_validos.to_numpy(float)
    filas_de = clips.reset_index(drop=True).groupby('file').indices          # fichero -> posiciones
    for fichero, c in crisis.groupby('file'):
        if fichero not in filas_de:
            continue
        i = filas_de[fichero]
        for inicio, fin in zip(c.inicio_s.to_numpy(float), c.fin_s.to_numpy(float)):
            d = np.maximum(np.maximum(inicio - hasta[i], desde[i] - fin), 0.0)
            distancia[i] = np.minimum(distancia[i], d)
    return distancia


def posiciones_aprender(clips, paciente, sesiones, nota_general, semilla=SEMILLA_MUESTRA):
    """Las filas de `clips` (posiciones) que enseñan al detector de un paciente con esas sesiones.

    Parámetros:
        clips: los clips en continuo, en orden y con índice 0, 1, 2... (alarmas.ordenar()), con 'distancia_crisis_s'
            (distancia_a_crisis()).
        nota_general: la nota del detector general (mezcla) de cada clip, en el mismo orden.
    Devuelve: (ictal, interictal): dos arrays de posiciones.
    """
    dentro = (clips.patient.to_numpy() == paciente) & clips.session.isin(sesiones).to_numpy()
    seg = clips.segundos_crisis.to_numpy(float)
    # 1) ⚡: clips con bastante crisis, y el mejor clip de cada crisis que no tenga ninguno así
    ictal = dentro & (seg >= MIN_SEGUNDOS_CRISIS)
    c = clips[dentro & (seg > 0)]
    if len(c):
        mejor = c.groupby('crisis_id').segundos_crisis.idxmax()
        cubiertas = set(clips.loc[ictal, 'crisis_id'])
        extra = [i for cid, i in mejor.items() if cid not in cubiertas]
        ictal[clips.index.get_indexer(extra)] = True
    # 2) 💤: lejos de las crisis; primero sus casi crisis, después al azar
    candidatos = np.flatnonzero(dentro & (seg == 0) & (clips.distancia_crisis_s.to_numpy(float) > MARGEN_CRISIS_S))
    nota = np.asarray(nota_general, dtype=float)[candidatos]
    casi = candidatos[nota >= NOTA_CASI_PROPIA]
    casi = casi[np.argsort(-nota[nota >= NOTA_CASI_PROPIA], kind='stable')][:MAX_INTERICTAL]
    resto = np.setdiff1d(candidatos, casi)
    rng = np.random.default_rng(semilla)
    hueco = max(MAX_INTERICTAL - len(casi), 0)
    elegidos = rng.choice(resto, size=min(hueco, len(resto)), replace=False) if hueco and len(resto) else np.array([], int)
    return np.flatnonzero(ictal), np.sort(np.concatenate([casi, elegidos]).astype(int))


def pesos_equilibrados(es_ictal):
    """Peso de cada clip para que entre todos los ⚡ pesen lo mismo que entre todos los 💤 (media 1)."""
    es_ictal = np.asarray(es_ictal, dtype=bool)
    n, n_ictal = len(es_ictal), int(es_ictal.sum())
    assert 0 < n_ictal < n, 'Hacen falta clips de las dos clases para afinar.'
    return np.where(es_ictal, n / (2 * n_ictal), n / (2 * (n - n_ictal))).astype(np.float32)


def filas_red(filas, es_ictal, peso):
    """Las columnas que pide ClipsEnMemoria (clase, peso, segundos, patient) para unas filas de clips."""
    return pd.DataFrame({'patient': filas.patient.to_numpy(), 'clase': np.where(es_ictal, 'ictal', 'interictal'),
                         'peso': peso, 'segundos': filas.segundos_validos.to_numpy(float)})
