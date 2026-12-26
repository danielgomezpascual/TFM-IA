"""
Afinar la DCRNN y el XGBoost generales con los clips de un paciente, y ponerles nota.

Motivo para cambiar: que cambie cómo se afina cada modelo al paciente.

    DCRNN  -> se COPIA cada red general (una por semilla) y se entrena unas pocas épocas con pasos pequeños (AJUSTE_RED),
              con la misma normalización global que la red general (la media y desviación de SU entrenamiento). La nota
              es la media de las semillas, como siempre.
    XGBoost -> los 400 árboles generales se quedan tal cual y se AÑADEN unos pocos árboles (ARBOLES_PROPIOS) que
              aprenden solo con los clips del paciente: corrigen lo que el general hace mal con él.
"""

import copy

import numpy as np

from tfm_comun.deteccion.modelo_general import puntuar as puntuar_xgb
from tfm_comun.deteccion.por_paciente.parametros import AJUSTE_RED, ARBOLES_PROPIOS
from tfm_comun.deteccion.por_paciente.tapado import ClipsConTapado
from tfm_comun.prediccion.modelos import xgboost_arboles
from tfm_comun.red.por_nino.entrenar import entrenar_fijo
from tfm_comun.red.reproducibilidad import fijar_semillas


def afinar_redes(redes_generales, semillas, lfft, filas, globales, dispositivo, probabilidad_canal=0.0,
                 ajustes=AJUSTE_RED):
    """Una red afinada por cada red general (semilla).

    Parámetros:
        lfft: (n, pasos, 16, 40) los clips que enseñan, sin normalizar. filas: aprender.filas_red() (clase, peso...).
        globales: (media, desviacion) de la red general (red/general/examen.redes_de_examen).
        probabilidad_canal: tapado (0 = sin tapar).
    """
    datos = ClipsConTapado(lfft, filas, 'ictal', 'global', dispositivo, globales=globales,
                           probabilidad_canal=probabilidad_canal)
    todas = np.arange(len(filas))
    afinadas = []
    for red, semilla in zip(redes_generales, semillas):
        fijar_semillas(semilla)
        afinadas.append(entrenar_fijo(copy.deepcopy(red), datos, todas, ajustes, semilla))
    del datos
    return afinadas


def afinar_xgboost(modelo_general, x, y, peso, ajustes, arboles=ARBOLES_PROPIOS, semilla=42):
    """Un XGBoost con los árboles del general + `arboles` nuevos que aprenden con (x, y, peso) del paciente.

    Parámetros:
        ajustes: los de F03.02.TUSZ (max_depth, learning_rate...); solo cambia cuántos árboles se añaden.
    """
    modelo = xgboost_arboles.crear({**ajustes, 'n_estimators': int(arboles)}, semilla)
    modelo.fit(x, y, sample_weight=peso, xgb_model=modelo_general.get_booster())
    return modelo


def puntuar_medidas(modelo, x):
    """La nota (0-1) de XGBoost para unas medidas (como deteccion/modelo_general.puntuar)."""
    return puntuar_xgb(modelo, x)
