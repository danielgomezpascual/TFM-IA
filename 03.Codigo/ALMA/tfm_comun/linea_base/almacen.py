"""
Calcular las medidas de muchos clips (por partes, para no llenar la memoria), guardarlas y volver a leerlas.

Motivo para cambiar: que cambie dónde o cómo se guardan las medidas.

Por qué se guardan: leer los ~40.000 clips de 🧒 CHB-MIT del disco tarda unos minutos; las medidas ocupan muy poco.
Se calculan una vez y, si nada ha cambiado (mismos clips, misma ejecución de F02.05), se reutilizan.

En disco (carpeta medidas/ del notebook):
    indice_medidas_<corpus>.csv          una fila por clip: id_clip y en qué fila de las matrices está
    medidas_<normalizacion>_<corpus>.npy matriz float32 (clips, 160): las medidas con esa normalización
    origen_medidas_<corpus>.json         de qué ejecución de F02.05 salen y con qué bandas, para saber si valen
"""

import json

import numpy as np
import pandas as pd

from tfm_comun.linea_base.medidas_clip import medidas_de_clips, nombres_medidas
from tfm_comun.linea_base.parametros import BANDAS_CLIP_HZ, MEDIDAS
from tfm_comun.red.clips.carga import cargar_lfft


def clips_distintos(filas):
    """Cada clip una sola vez (en el reparto sale en varias rondas), ordenado por fichero para leer de seguido."""
    return (filas[['id_clip', 'ruta_clips', 'fila']].drop_duplicates('id_clip')
            .sort_values(['ruta_clips', 'fila']).reset_index(drop=True))


def calcular_medidas(clips, ruta_clips, normalizaciones, por_parte=2000, progreso=None):
    """Las medidas de unos clips con cada normalización: {normalizacion: array (clips, 160)}.

    Parámetros:
        clips: salida de clips_distintos(). ruta_clips: carpeta clips/ de F02.05.
        por_parte: cuántos clips se leen a la vez (2.000 de 🧒 CHB-MIT ≈ 150 MB en memoria).
        progreso: opcional, p. ej. tqdm, para ver el avance.
    """
    salida = {n: np.empty((len(clips), len(nombres_medidas())), dtype=np.float32) for n in normalizaciones}
    partes = range(0, len(clips), por_parte)
    for inicio in (partes if progreso is None else progreso(partes)):
        parte = clips.iloc[inicio:inicio + por_parte]
        lfft = cargar_lfft(parte, ruta_clips)
        for n in normalizaciones:
            salida[n][inicio:inicio + len(parte)] = medidas_de_clips(lfft, n)
    return salida


def _rutas(carpeta, corpus, normalizaciones):
    return (carpeta / f'indice_medidas_{corpus}.csv', carpeta / f'origen_medidas_{corpus}.json',
            {n: carpeta / f'medidas_{n}_{corpus}.npy' for n in normalizaciones})


def guardar_medidas(carpeta, corpus, clips, medidas, origen):
    """Guarda el índice, una matriz por normalización y de dónde salen (origen: dict, p. ej. fecha de F02.05)."""
    carpeta.mkdir(parents=True, exist_ok=True)
    ruta_indice, ruta_origen, rutas = _rutas(carpeta, corpus, medidas)
    clips[['id_clip']].assign(posicion=np.arange(len(clips))).to_csv(ruta_indice, index=False)
    for n, matriz in medidas.items():
        np.save(rutas[n], matriz)
    origen = {**origen, 'bandas_hz': BANDAS_CLIP_HZ, 'medidas': list(MEDIDAS), 'normalizaciones': list(medidas)}
    ruta_origen.write_text(json.dumps(origen, indent=4, ensure_ascii=False, default=str), encoding='utf-8')
    return ruta_indice, rutas


def leer_medidas(carpeta, corpus, clips, normalizaciones, origen):
    """Las medidas guardadas, si valen para estos clips y este origen; si no, None (hay que calcularlas).

    Valen si: existen todos los ficheros, el origen es el mismo (misma ejecución de F02.05, mismas bandas) y
    están todos los clips que se piden. Devuelve {normalizacion: array} en el orden de `clips`.
    """
    ruta_indice, ruta_origen, rutas = _rutas(carpeta, corpus, normalizaciones)
    if not (ruta_indice.exists() and ruta_origen.exists() and all(r.exists() for r in rutas.values())):
        return None
    guardado = json.loads(ruta_origen.read_text(encoding='utf-8'))
    esperado = json.loads(json.dumps({**origen, 'bandas_hz': BANDAS_CLIP_HZ, 'medidas': list(MEDIDAS)}, default=str))
    if any(guardado.get(k) != v for k, v in esperado.items()):
        return None
    posicion = pd.read_csv(ruta_indice).set_index('id_clip').posicion
    if not clips.id_clip.isin(posicion.index).all():
        return None
    filas = posicion.loc[clips.id_clip].to_numpy()
    return {n: np.load(rutas[n], mmap_mode='r')[filas] for n in normalizaciones}
