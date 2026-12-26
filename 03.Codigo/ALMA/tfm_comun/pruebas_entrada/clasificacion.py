"""
F05.00.TUSZ · La prueba de la entrada en la clasificación (🏥 TUSZ): el mismo XGBoost de 3 clases con cada receta.

Motivo para cambiar: que cambie qué crisis entran, cómo se examina una receta o cómo se decide si gana.

En sencillo, para cada receta:
    1. Las crisis de 🔵 train + 🟡 dev, con su clip del inicio (F05.01.TUSZ) y las 3 clases (♦️ CF, 🔷 GN con las CT,
       🔹 AB), como el modelo de F05.05.TUSZ.
    2. Validación cruzada por pliegues de paciente (clasificacion/validacion.py): cada crisis la clasifica un modelo
       que nunca vio a su paciente. 🟢 eval no se toca.
    3. La F1 macro de cada receta y su diferencia con A, sorteando pacientes por parejas (clasificacion/metricas.py).
"""

import pandas as pd

from tfm_comun.clasificacion.clases import a_tres_clases
from tfm_comun.clasificacion.clip_ancho import inicio_en_edf
from tfm_comun.clasificacion.datos_contexto import ruta_crisis_contexto
from tfm_comun.clasificacion.metricas import cifras, diferencia
from tfm_comun.clasificacion.parametros import AJUSTES_XGBOOST_CLASIFICACION
from tfm_comun.clasificacion.validacion import validacion_cruzada
from tfm_comun.pruebas_entrada.parametros import CIFRA_CLASIFICACION

MODELO = 'xgboost_medidas'   # el XGBoost de la línea base de la clasificación (clasificacion/modelos.py)


def crisis_con_pliegue(corpus='tusz'):
    """Las crisis de 🔵 train + 🟡 dev (con pliegue), con 3 clases y el segundo del EDF en que empieza su clip.

    Salen de la lista vigente de F05.01.TUSZ (01_datos_contexto), la de los clips que hay hoy en F02.05. Solo las crisis que
    ya estaban en la versión anterior, como F05.10.TUSZ: así se examinan siempre las mismas.
    """
    todas = a_tres_clases(pd.read_csv(ruta_crisis_contexto(corpus), low_memory=False))
    crisis = todas[todas.pliegue.notna() & todas.en_version_anterior].reset_index(drop=True)
    crisis['pliegue'] = crisis.pliegue.astype(int)
    crisis['inicio_edf_s'] = crisis.id_clip.map(inicio_en_edf)
    return crisis


def validar(crisis, medidas, progreso=None):
    """Las notas de validación cruzada del XGBoost de 3 clases con unas medidas (una fila por crisis)."""
    notas, _ = validacion_cruzada(MODELO, crisis, medidas, AJUSTES_XGBOOST_CLASIFICACION, progreso)
    return notas


def comparar_con_base(notas, notas_base, cifra=CIFRA_CLASIFICACION):
    """Una receta frente a A: cuánto cambia la F1 macro, con intervalo por parejas, y si gana (intervalo entero > 0)."""
    d, desde, hasta = diferencia(notas, notas_base, cifra)
    return {f'cambio de {cifra}': d, 'desde': desde, 'hasta': hasta, 'gana': bool(desde > 0)}


def cifras_receta(notas):
    """Las cifras de una receta (F1 macro, F1 ponderada, exactitud equilibrada y AUC de cada clase)."""
    return cifras(notas)
