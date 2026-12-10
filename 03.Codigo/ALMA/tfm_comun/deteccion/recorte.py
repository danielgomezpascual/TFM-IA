"""
Las medidas del 💤 que entrena, con su recorte de F02.06.TUSZ (dura lo que un ⚡ del mismo paciente).

Motivo para cambiar: que cambie cómo se aplica el recorte a las medidas de la línea base.

En sencillo: las medidas guardadas (linea_base/almacen.py) son del clip entero, como en el examen. Pero al ENTRENAR,
F02.06.TUSZ dijo que cada 💤 tiene que durar lo que un ⚡ de su paciente (si no, "clip corto" delataría la crisis).
Así que, solo para esos clips (unos pocos miles), se vuelven a leer, se recortan y se miden otra vez.
"""

import numpy as np
import pandas as pd

from tfm_comun.linea_base.medidas_clip import medidas_de_clips
from tfm_comun.listo_red.relleno import recortar
from tfm_comun.red.clips.carga import cargar_lfft


def medidas_recortadas(filas, ruta_clips, normalizacion, por_parte=4000):
    """Medidas (filas, 160) de unas filas, recortando cada clip a su columna 'segundos'.

    Parámetros:
        filas: filas del reparto con 'ruta_clips', 'fila' y 'segundos' (filas_entrenar() ya pone 'segundos').
        ruta_clips: carpeta clips/ de F02.05. normalizacion: la de las medidas ('ninguna', 'clip'...).
    """
    filas = filas.reset_index(drop=True)
    salida = np.empty((len(filas), 160), dtype=np.float32)
    for inicio in range(0, len(filas), por_parte):
        parte = filas.iloc[inicio:inicio + por_parte]
        lfft = recortar(cargar_lfft(parte, ruta_clips), parte.segundos.to_numpy())
        salida[inicio:inicio + len(parte)] = medidas_de_clips(lfft, normalizacion)
    return salida


def matriz_entreno(entreno, medidas, posicion, ruta_clips, normalizacion, recortadas=None):
    """La matriz para entrenar: las medidas guardadas y, en las filas recortadas, las medidas con recorte.

    Parámetros:
        entreno: filas para entrenar (con 'segundos'). medidas: array (clips, 160) de esa normalización.
        posicion: Serie {id_clip: fila de `medidas`}.
        recortadas: opcional, DataFrame (índice id_clip, 160 columnas) con las medidas recortadas ya calculadas
            (para no repetir el cálculo en cada modelo). Si falta alguna, se calcula.
    Devuelve: (x, n_recortadas).
    """
    x = np.asarray(medidas[posicion.loc[entreno.id_clip].to_numpy()], dtype=np.float32).copy()
    corto = (entreno.segundos < entreno.segundos_validos - 1e-6).to_numpy()
    if corto.any():
        filas = entreno[corto]
        if recortadas is not None and filas.id_clip.isin(recortadas.index).all():
            x[corto] = recortadas.loc[filas.id_clip].to_numpy(dtype=np.float32)
        else:
            x[corto] = medidas_recortadas(filas, ruta_clips, normalizacion)
    return x, int(corto.sum())


def tabla_recortadas(entreno, ruta_clips, normalizacion):
    """Las medidas recortadas de todas las filas de entrenamiento que lo necesitan: DataFrame (índice id_clip)."""
    corto = entreno[(entreno.segundos < entreno.segundos_validos - 1e-6)].drop_duplicates('id_clip')
    if corto.empty:
        return pd.DataFrame(np.empty((0, 160), dtype=np.float32), index=pd.Index([], name='id_clip'))
    return pd.DataFrame(medidas_recortadas(corto, ruta_clips, normalizacion), index=pd.Index(corto.id_clip, name='id_clip'))
