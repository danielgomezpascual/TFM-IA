"""
Un XGBoost general para 🏥 TUSZ: aprende con muchos pacientes y pone nota a clips de pacientes que no ha visto.

Motivo para cambiar: que cambie cómo se entrena, se elige o se puntúa el modelo general.

En sencillo: en 🧒 CHB-MIT hay un modelo por niño y ronda (F03.02.CHB). En 🏥 TUSZ hay UN modelo para todos: tiene
que reconocer una crisis en un paciente que no ha visto nunca. Es más difícil, pero es lo que haría un detector en un
hospital: funcionar con el paciente que llega.

    1. elegir_ajustes(): cada combinación de la rejilla se entrena con 🔵 train y se mide en 🟡 dev. Gana la de más AUC.
    2. entrenar(): un XGBoost con los pesos de F02.06.TUSZ (en cada paciente, ⚡ y 💤 pesan lo mismo).
    3. puntuar(): la nota (0-1) de cada clip del examen. Cuanto más alta, más "esto es una crisis".
"""

import time

import numpy as np
import pandas as pd

from tfm_comun.deteccion.conjuntos import conjunto, pacientes_compartidos
from tfm_comun.deteccion.metricas import auc
from tfm_comun.deteccion.recorte import matriz_entreno
from tfm_comun.deteccion.parametros import SEMILLA_DETECCION
from tfm_comun.prediccion.modelos import xgboost_arboles

COLUMNAS_NOTA = ['examen', 'split', 'pliegue', 'patient', 'session', 'file', 'id_tramo', 'id_clip', 'clip_desde_s',
                 'segundos', 'clase', 'tipo', 'grupo', 'crisis_id', 'nota']


def etiquetas(filas, clase_positiva='ictal'):
    """1 = ⚡ ictal, 0 = 💤 interictal."""
    return (filas.clase == clase_positiva).to_numpy(int)


def entrenar(x, y, peso, ajustes, semilla=SEMILLA_DETECCION):
    """Un XGBoost entrenado con las medidas x, las etiquetas y y los pesos de F02.06."""
    modelo = xgboost_arboles.crear(ajustes, semilla)
    modelo.fit(x, y, sample_weight=peso)
    return modelo


def puntuar(modelo, x):
    """La nota (0-1) de cada fila de x: la probabilidad de ⚡ que da el modelo."""
    return modelo.predict_proba(x)[:, 1].astype(np.float32)


def tabla_notas(examinar, nota, examen):
    """Las notas de un examen como tabla (columnas COLUMNAS_NOTA)."""
    return examinar.assign(examen=examen, nota=nota)[COLUMNAS_NOTA].reset_index(drop=True)


def elegir_ajustes(rejilla, x_entreno, y_entreno, peso_entreno, x_dev, y_dev, semilla=SEMILLA_DETECCION,
                   progreso=None):
    """Prueba cada combinación de la rejilla (aprende con 🔵 train, se mide en 🟡 dev) y elige la de más AUC.

    Devuelve: (tabla, mejor): tabla con una fila por combinación (sus ajustes, AUC en 🟡 dev y segundos) y los
    ajustes ganadores. Con empate (diferencia < 0,002), gana la más sencilla (la primera de la rejilla).
    """
    filas = []
    for ajustes in (rejilla if progreso is None else progreso(rejilla)):
        inicio = time.perf_counter()
        modelo = entrenar(x_entreno, y_entreno, peso_entreno, ajustes, semilla)
        filas.append({**ajustes, 'auc_dev': auc(puntuar(modelo, x_dev), y_dev),
                      'segundos': time.perf_counter() - inicio})
    tabla = pd.DataFrame(filas)
    mejor_auc = tabla.auc_dev.max()
    ganadora = int(np.flatnonzero(tabla.auc_dev >= mejor_auc - 0.002)[0])
    tabla['elegida'] = np.where(np.arange(len(tabla)) == ganadora, '✅', '')
    return tabla, dict(rejilla[ganadora])


def importancia(modelo):
    """Cuánto usa el modelo cada medida (ganancia de XGBoost, suma 1)."""
    return xgboost_arboles.pesos_explicativos(modelo)


def examen_completo(reparto, examen, medidas, posicion, ruta_clips, normalizacion, ajustes, recortadas=None,
                    con_pesos=True, semilla=SEMILLA_DETECCION):
    """Un examen entero: elegir sus filas, entrenar el modelo y poner nota a cada clip del examen.

    Parámetros:
        reparto: reparto_final_tusz.csv. examen: 'dev', 'eval' o 'pliegue_<k>' (conjuntos.py).
        medidas: array (clips, 160) de la normalización. posicion: Serie {id_clip: fila de medidas}.
        recortadas: medidas recortadas ya calculadas (recorte.tabla_recortadas), para no repetirlas.
    Devuelve: (notas, modelo, info). info dice con qué se entrenó (para las comprobaciones).
    """
    inicio = time.perf_counter()
    entreno, examinar = conjunto(reparto, examen, con_pesos)
    x, recortes = matriz_entreno(entreno, medidas, posicion, ruta_clips, normalizacion, recortadas)
    modelo = entrenar(x, etiquetas(entreno), entreno.peso.to_numpy(), ajustes, semilla)
    nota = puntuar(modelo, np.asarray(medidas[posicion.loc[examinar.id_clip].to_numpy()], dtype=np.float32))
    info = {'examen': examen, 'splits_entreno': sorted(entreno.split.unique()),
            'clips_entreno': len(entreno), 'pacientes_entreno': entreno.patient.nunique(),
            'clips_examen': len(examinar), 'pacientes_examen': examinar.patient.nunique(),
            'recortadas': recortes, 'por_recortar': int((entreno.segundos < entreno.segundos_validos - 1e-6).sum()),
            'pacientes_compartidos': len(pacientes_compartidos(entreno, examinar)),
            'segundos': time.perf_counter() - inicio}
    return tabla_notas(examinar, nota, examen), modelo, info
