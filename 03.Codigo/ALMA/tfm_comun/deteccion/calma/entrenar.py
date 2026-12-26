"""Elegir la calma al azar, entrenar XGBoost también con ella y poner nota a todo el EEG (F04.17.TUSZ).

Motivo para cambiar: que cambie cómo entra la calma de los pacientes sin crisis en el entrenamiento.

La receta es la de E0 (F04.02.TUSZ): mismas filas, pesos, ajustes y semilla. Solo se AÑADEN filas 💤. Cada paciente sin
crisis lleva el pliegue con el que F04.06.TUSZ lo examina, y nunca entrena al modelo de ese pliegue.
"""

import numpy as np
import pandas as pd

from tfm_comun.deteccion.calma import parametros as P
from tfm_comun.deteccion.calma.medidas import leer_paciente
from tfm_comun.deteccion.conjuntos import conjunto
from tfm_comun.deteccion.modelo_general import entrenar, etiquetas, puntuar
from tfm_comun.deteccion.recorte import matriz_entreno


def elegir_calma(carpeta, sin_crisis, pliegue_de, progreso=None):
    """(filas, medidas) de la calma elegida: clips al azar, sin solape, sin dudosas ni planos, con tope por paciente."""
    rng, filas, medidas = np.random.default_rng(P.SEMILLA), [], []
    for p in (sorted(sin_crisis) if progreso is None else progreso(sorted(sin_crisis), desc='elegir', leave=False)):
        t, x = leer_paciente(carpeta, p)
        hueco = (t.clip_desde_s // P.SEPARACION_S).astype(int)
        # uno de cada 6 clips (saltos de 2 s -> 12 s): los que empiezan justo al principio de su hueco de 12 s
        vale = ((t.clip_desde_s - hueco * P.SEPARACION_S < 2 - 1e-6) & (t.segundos_validos >= P.SEPARACION_S - 1e-6)
                & ~t.dudoso.astype(bool) & (t.pico_uv >= P.PICO_MIN_UV))
        i = np.flatnonzero(vale.to_numpy())
        if len(i) == 0:
            continue
        i = np.sort(rng.choice(i, min(len(i), P.CLIPS_POR_PACIENTE), replace=False))
        filas.append(t.iloc[i].assign(patient=p, pliegue=int(pliegue_de[p])))
        medidas.append(x[i])
    return pd.concat(filas, ignore_index=True), np.concatenate(medidas)


def entrenar_pliegue(reparto, k, base, calma, x_calma, fraccion):
    """Un XGBoost del pliegue k. fraccion: parte del peso total para la calma (0 = E0, tal cual).

    base: {'medidas', 'posicion', 'ruta_clips', 'normalizacion', 'recortadas', 'ajustes'} de F04.02.TUSZ.
    Devuelve: (modelo, info).
    """
    entreno, _ = conjunto(reparto, f'pliegue_{k}')
    x, _ = matriz_entreno(entreno, base['medidas'], base['posicion'], base['ruta_clips'], base['normalizacion'], base['recortadas'])
    y, peso = etiquetas(entreno), entreno.peso.to_numpy(float)
    info = {'pliegue': k, 'clips de antes': len(entreno), 'clips de calma': 0, 'pacientes de calma': 0, 'peso de un clip de calma': 0.0,
            'parte del peso': 0.0, 'comparte pacientes': 0}
    if fraccion > 0:
        usa = (calma.pliegue != k).to_numpy()
        c = calma[usa]
        por_paciente = 1 / c.groupby('patient').patient.transform('size').to_numpy(float)         # cada paciente pesa 1
        nuevo = por_paciente * (peso.sum() * fraccion / (1 - fraccion) / c.patient.nunique())
        x, y, peso = np.concatenate([x, x_calma[usa]]), np.concatenate([y, np.zeros(len(c), int)]), np.concatenate([peso, nuevo])
        info.update({'clips de calma': len(c), 'pacientes de calma': c.patient.nunique(),
                     'peso de un clip de calma': float(np.median(nuevo) / np.median(entreno.peso)),
                     'parte del peso': float(nuevo.sum() / peso.sum()), 'comparte pacientes': len(set(c.patient) & set(entreno.patient))})
    return entrenar(x, y, peso, base['ajustes']), info


def puntuar_todo(modelos, carpeta, pliegue_de, progreso=None):
    """La nota de cada clip del EEG. modelos: {nombre: {pliegue: modelo}}. Devuelve file, clip_desde_s y una columna por nombre."""
    partes = []
    pacientes = sorted(pliegue_de.index)
    for p in (pacientes if progreso is None else progreso(pacientes, desc='poner nota', leave=False)):
        t, x = leer_paciente(carpeta, p)
        if len(t):
            partes.append(t[['file', 'clip_desde_s']].assign(**{n: np.round(puntuar(m[int(pliegue_de[p])], x), 5) for n, m in modelos.items()}))
    return pd.concat(partes, ignore_index=True)
