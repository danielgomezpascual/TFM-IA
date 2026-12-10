"""Validación cruzada de la DCRNN de clasificación: los mismos 5 pliegues que la línea base (F04.02.TUSZ).

Motivo para cambiar: que cambie cómo se reparten pliegues, validación y semillas en la red de clasificación.

Por pliegue: se aprende con los otros 4 (apartando un 10 % de sus pacientes para saber cuándo parar), se entrenan
3 redes (semillas) y la nota de cada crisis del pliegue es la MEDIA de las 3. Las notas de cada pliegue se guardan
en disco con una "huella" (qué datos y qué receta): si se vuelve a ejecutar sin cambiar nada, se leen en vez de
entrenar otra vez.
"""

import hashlib
import json

import numpy as np
import pandas as pd

from tfm_comun.clasificacion.entreno_red import datos_en_memoria, entrenar, probabilidades
from tfm_comun.clasificacion.clases import clases_presentes
from tfm_comun.clasificacion.pesos import pesos_por_clase
from tfm_comun.clasificacion.red import crear_red
from tfm_comun.clasificacion.validacion import COLUMNAS_NOTA
from tfm_comun.red.clips.normalizar import estadisticos_globales


def apartar_validacion(crisis, fraccion, semilla=0):
    """Máscara de las crisis de validación: pacientes enteros, con al menos un paciente de cada clase.

    En sencillo: se apartan ~10 % de los pacientes. Como de CT y AB hay muy pocos, primero se asegura uno de cada
    clase (empezando por la más rara) y luego se completa al azar.
    """
    rng = np.random.default_rng(semilla)
    n = max(len(clases_presentes(crisis.clase_tang)), int(round(fraccion * crisis.patient.nunique())))
    elegidos = []
    for clase in crisis.clase_tang.value_counts().sort_values().index:     # de la más rara a la más común
        candidatos = sorted(set(crisis.patient[crisis.clase_tang == clase]) - set(elegidos))
        if candidatos and not crisis.patient.isin(elegidos)[crisis.clase_tang == clase].any():
            elegidos.append(rng.choice(candidatos))
    resto = sorted(set(crisis.patient) - set(elegidos))
    elegidos += list(rng.choice(resto, size=max(0, n - len(elegidos)), replace=False))
    return crisis.patient.isin(elegidos).to_numpy()


def huella(*partes):
    """Un código corto que cambia si cambia cualquier parte (receta, datos, semillas...)."""
    return hashlib.sha1(json.dumps(partes, sort_keys=True, default=str).encode()).hexdigest()[:12]


def huella_pliegue(crisis, k, nombre, receta, arquitectura, ajustes, semillas, fraccion, base_huella):
    """La huella de las redes de un pliegue: la misma receta y los mismos datos dan siempre el mismo código.

    La usan validacion_cruzada_red() (notas guardadas de F04.03-F04.06) y modelos_pliegue.py (redes guardadas de F04.07):
    si las dos huellas coinciden, las redes guardadas son exactamente las de la validación cruzada de su notebook.
    """
    return huella(base_huella, nombre, receta, arquitectura, ajustes, list(semillas), fraccion, int(k),
                  sorted(crisis.crisis_id))


def redes_pliegue(crisis, lfft, k, receta, arquitectura, ajustes, semillas, fraccion, dispositivo, codificador=None):
    """Las redes del pliegue k (una por semilla), entrenadas con los OTROS pliegues. No pone notas.

    Devuelve: (redes, globales, historial). globales = (media, desviación) del entrenamiento de este pliegue: hacen falta
    para normalizar cualquier clip que se le dé después a estas redes (F04.07 y F04.08.TUSZ).
    """
    examen = (crisis.pliegue == k).to_numpy()
    entreno = crisis[~examen].reset_index(drop=True)
    lfft_entreno = lfft[~examen]
    # 1) Pesos de clase y normalización con el entrenamiento de este pliegue
    pesos = pesos_por_clase(entreno)
    entreno = entreno.assign(peso_clase=entreno.clase_tang.map(pesos))
    globales = estadisticos_globales(lfft_entreno)
    datos_ent = datos_en_memoria(lfft_entreno, entreno, dispositivo, globales, receta['segundos_max'])
    # 2) Validación: pacientes enteros del entrenamiento
    valida = apartar_validacion(entreno, fraccion, semilla=k)
    aprende_pos, valida_pos = np.flatnonzero(~valida), np.flatnonzero(valida)
    # 3) Una red por semilla
    redes, historiales = [], []
    for semilla in semillas:
        red = crear_red(arquitectura, semilla, dispositivo, codificador if receta['preentreno'] else None)
        red, historial = entrenar(red, datos_ent, aprende_pos, valida_pos, ajustes, semilla)
        redes.append(red)
        historiales.append(historial.assign(pliegue=int(k), semilla=semilla,
                                            pacientes_valida=int(entreno.patient[valida].nunique())))
    return redes, globales, pd.concat(historiales, ignore_index=True)


def un_pliegue(crisis, lfft, k, receta, arquitectura, ajustes, semillas, fraccion, dispositivo, codificador=None):
    """Notas (media de las semillas) de las crisis del pliegue k, entrenando con los demás. Devuelve (probs, historial)."""
    redes, globales, historial = redes_pliegue(crisis, lfft, k, receta, arquitectura, ajustes, semillas, fraccion,
                                               dispositivo, codificador)
    examen = (crisis.pliegue == k).to_numpy()
    examinar = crisis[examen].assign(peso_clase=1.0).reset_index(drop=True)
    datos_exa = datos_en_memoria(lfft[examen], examinar, dispositivo, globales, receta['segundos_max'])
    probs = [probabilidades(red, datos_exa, np.arange(len(examinar))) for red in redes]
    return np.mean(probs, axis=0), historial


def validacion_cruzada_red(nombre, crisis, lfft, receta, arquitectura, ajustes, semillas, fraccion, dispositivo,
                           carpeta, base_huella, codificador=None, reentrenar=False, progreso=None):
    """Notas de un peldaño para todas las crisis con pliegue (mismo formato que validacion.validacion_cruzada()).

    Parámetros:
        nombre: el peldaño. crisis: las de 🔵 train + 🟡 dev (con 'pliegue'). lfft: sus clips, en el mismo orden.
        receta: la de PELDANOS_CLASIFICACION. carpeta: dónde se guardan las notas de cada pliegue.
        base_huella: lo que define los datos (p. ej. fechas de F04.01 y F02.05). codificador: estado del preentreno.
    Devuelve: (notas, historial, leidos): leidos = cuántos pliegues se leyeron de disco.
    """
    crisis = crisis.reset_index(drop=True)
    carpeta.mkdir(parents=True, exist_ok=True)
    clases = clases_presentes(crisis.clase_tang)
    assert arquitectura.get('n_clases', 4) == len(clases), f'La red da {arquitectura.get("n_clases", 4)} notas y hay {len(clases)} clases.'
    probabilidad = np.full((len(crisis), len(clases)), np.nan, dtype=np.float32)
    historiales, leidos = [], 0
    pliegues = sorted(crisis.pliegue.unique())
    for k in (pliegues if progreso is None else progreso(pliegues, desc=nombre)):
        codigo = huella_pliegue(crisis, k, nombre, receta, arquitectura, ajustes, semillas, fraccion, base_huella)
        ruta, ruta_hist = carpeta / f'pliegue_{int(k)}.npz', carpeta / f'historial_pliegue_{int(k)}.csv'
        examen = (crisis.pliegue == k).to_numpy()
        if ruta.exists() and ruta_hist.exists() and not reentrenar:
            try:
                guardado = dict(np.load(ruta, allow_pickle=False))
            except ValueError:                                   # fichero de un formato antiguo: se vuelve a entrenar
                guardado = {'huella': ''}
            if str(guardado['huella']) == codigo and (guardado['crisis_id'] == crisis.crisis_id[examen].to_numpy(str)).all():
                probabilidad[examen] = guardado['probabilidad']
                historiales.append(pd.read_csv(ruta_hist))
                leidos += 1
                continue
        probs, historial = un_pliegue(crisis, lfft, k, receta, arquitectura, ajustes, semillas, fraccion, dispositivo,
                                      codificador)
        probabilidad[examen] = probs
        np.savez(ruta, huella=codigo, crisis_id=crisis.crisis_id[examen].to_numpy(str), probabilidad=probs)
        historial.to_csv(ruta_hist, index=False)
        historiales.append(historial)
    notas = crisis.assign(modelo=nombre)[COLUMNAS_NOTA].copy()
    for i, c in enumerate(clases):
        notas[f'prob_{c}'] = probabilidad[:, i]
    notas['prediccion'] = np.array(clases)[np.nanargmax(probabilidad, axis=1)]
    notas['acierto'] = notas.prediccion == notas.clase_tang
    return notas, pd.concat(historiales, ignore_index=True), leidos
