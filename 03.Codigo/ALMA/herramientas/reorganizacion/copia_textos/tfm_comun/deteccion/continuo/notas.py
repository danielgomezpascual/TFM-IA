"""
Poner nota a los clips del examen en continuo con los modelos YA ELEGIDOS (no se entrena nada nuevo).

Motivo para cambiar: que cambie cómo se recuperan los modelos o cómo se puntúan los clips en continuo.

    - Redes (GRU de F03.04.TUSZ, DCRNN de F03.05.TUSZ): se leen las redes guardadas del examen 'dev' (aprendieron con
      🔵 train) con red/general/examen.redes_de_examen(), y puntúan igual que en su notebook (red/general/puntuar.py).
    - XGBoost (F03.02.TUSZ): no se guardó el modelo, pero es determinista (semilla 42): se vuelve a entrenar IGUAL
      (mismas filas de 🔵 train, mismas medidas, mismos ajustes) y se comprueba que da las mismas notas que en F03.02.
"""

import numpy as np
import pandas as pd

from tfm_comun.deteccion.conjuntos import conjunto
from tfm_comun.deteccion.modelo_general import entrenar, etiquetas, puntuar
from tfm_comun.deteccion.recorte import matriz_entreno, tabla_recortadas
from tfm_comun.linea_base.almacen import clips_distintos, leer_medidas
from tfm_comun.linea_base.medidas_clip import medidas_de_clips
from tfm_comun.red.clips.carga import cargar_lfft
from tfm_comun.red.general.puntuar import notas_por_partes


def filas_para_puntuar(clips):
    """Las columnas que piden las funciones de puntuar: peso 1 y los segundos reales de cada clip (sin recortar)."""
    return clips.assign(peso=1.0, segundos=clips.segundos_validos)


def notas_red(redes, globales, clips, ruta_clips, normalizacion, dispositivo, progreso=None):
    """Nota (media de las semillas) de cada clip del continuo, en el orden de `clips`."""
    return notas_por_partes(redes, filas_para_puntuar(clips), ruta_clips, normalizacion, dispositivo,
                            progreso=progreso, globales=globales)


def xgboost_de_examen(reparto, examen, ruta_medidas, ruta_clips_f0205, normalizacion, ajustes, origen, extra=None):
    """Vuelve a entrenar el XGBoost de un examen de F03.02.TUSZ, igual que allí. Devuelve (modelo, notas del examen).

    Parámetros:
        ruta_medidas: carpeta medidas/ de F03.02.TUSZ. origen: el mismo diccionario con el que se guardaron las medidas
            (fechas de F02.05/F02.06 y formato de los clips): si no coincide, para (habría que repetir F03.02.TUSZ).
        ajustes: los elegidos en F03.02.TUSZ (configuracion_tusz.json, 'ajustes_elegidos').
    Las notas del examen sirven para comprobar que el modelo es el mismo (se comparan con notas_tusz.csv de F03.02).
        extra: opcional, (x, peso) de clips 💤 que se AÑADEN al entrenamiento (los casi crisis de F03.10.TUSZ):
            x (n, 160) con las mismas medidas y peso (n,). None = exactamente el modelo de F03.02.TUSZ.
    """
    entreno, examinar = conjunto(reparto, examen)
    clips = clips_distintos(reparto[reparto.usar])
    medidas = leer_medidas(ruta_medidas, 'tusz', clips, (normalizacion,), origen)
    assert medidas is not None, 'Las medidas de F03.02.TUSZ no valen para este reparto: ejecuta antes F03.02.TUSZ.'
    posicion = pd.Series(np.arange(len(clips)), index=clips.id_clip)
    recortadas = tabla_recortadas(entreno, ruta_clips_f0205, normalizacion)
    x, _ = matriz_entreno(entreno, medidas[normalizacion], posicion, ruta_clips_f0205, normalizacion, recortadas)
    y, peso = etiquetas(entreno), entreno.peso.to_numpy()
    if extra is not None and len(extra[0]):
        x = np.vstack([x, np.asarray(extra[0], dtype=np.float32)])
        y = np.concatenate([y, np.zeros(len(extra[0]), dtype=y.dtype)])
        peso = np.concatenate([peso, np.asarray(extra[1], dtype=float)])
    modelo = entrenar(x, y, peso, ajustes)
    x_examen = np.asarray(medidas[normalizacion][posicion.loc[examinar.id_clip].to_numpy()], dtype=np.float32)
    return modelo, examinar.assign(nota=puntuar(modelo, x_examen))[['id_clip', 'nota']]


def notas_xgboost(modelo, clips, ruta_clips, normalizacion, por_parte=20000, progreso=None):
    """Nota de XGBoost para cada clip del continuo: las 160 medidas de cada clip (por partes) y su probabilidad de ⚡."""
    clips = clips.reset_index(drop=True)
    salida = np.empty(len(clips), dtype=np.float32)
    partes = range(0, len(clips), por_parte)
    for inicio in (partes if progreso is None else progreso(partes, leave=False)):
        parte = clips.iloc[inicio:inicio + por_parte]
        salida[inicio:inicio + len(parte)] = puntuar(modelo, medidas_de_clips(cargar_lfft(parte, ruta_clips), normalizacion))
    return salida
