"""
Guardar los clips de los casi crisis aparte (un .npy por paciente) y volver a leerlos (F03.09.TUSZ → F03.10.TUSZ).

Motivo para cambiar: que cambie dónde o cómo se guardan los casi crisis.

Por qué aparte: así el reentreno no depende de la carpeta enorme del continuo de 🔵 train (se puede borrar después) y
los casi crisis quedan como un conjunto fijo y con huella.

Truco de rutas: las funciones que leen clips (red/clips/carga.py) los buscan en la carpeta clips/ de F02.05 más la
columna 'ruta_clips'. Para no cambiarlas, 'ruta_clips' de cada casi crisis se apunta RELATIVA a esa carpeta (con
'..'), así se leen igual que cualquier otro clip.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd

from tfm_comun.adaptador.disco import cargar_clips, guardar_clips
from tfm_comun.red.por_nino.almacen_redes import huella

COLUMNAS_CASI = ['split', 'patient', 'session', 'file', 'id_clip', 'ruta_clips', 'fila', 'clip_desde_s',
                 'segundos_validos', 'pico_uv', 'nota', 'distancia_s', 'lado', 'origen']


def relativa(destino, base):
    """La ruta de `destino` vista desde `base` (con '..' si hace falta), con barras '/'."""
    return os.path.relpath(Path(destino), Path(base)).replace('\\', '/')


def guardar_casi(casi, ruta_continuo, carpeta, ruta_clips_base):
    """Copia los clips de los casi crisis a carpeta/clips/<paciente>.npy y devuelve su tabla lista para entrenar.

    Parámetros:
        casi: elegir.elegir_casi() (con 'ruta_clips' y 'fila' del continuo). ruta_continuo: carpeta clips/ de F03.06.
        ruta_clips_base: carpeta clips/ de F02.05 (entorno/rutas.ruta_clips): 'ruta_clips' sale relativa a ella.
    """
    partes = []
    for paciente, g in casi.groupby('patient', sort=True):
        trozos = [np.asarray(cargar_clips(ruta_continuo / ruta, h.fila.tolist())) for ruta, h in g.groupby('ruta_clips', sort=False)]
        orden = pd.concat([h for _, h in g.groupby('ruta_clips', sort=False)])
        destino = carpeta / 'clips' / f'{paciente}.npy'
        guardar_clips(destino, np.concatenate(trozos))
        partes.append(orden.assign(origen=orden.ruta_clips + '#' + orden.fila.astype(str),
                                   ruta_clips=relativa(destino, ruta_clips_base), fila=np.arange(len(orden)),
                                   id_clip='casi_' + orden.id_clip.astype(str)))
    if not partes:
        return pd.DataFrame(columns=COLUMNAS_CASI)
    return pd.concat(partes, ignore_index=True)[COLUMNAS_CASI]


def huella_casi(casi):
    """Un código que cambia si cambia el conjunto de casi crisis (qué clips son)."""
    return huella({'casi': sorted(casi.id_clip.astype(str))})
