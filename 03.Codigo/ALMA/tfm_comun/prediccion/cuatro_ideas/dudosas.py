"""
Idea 3: la misma GRU, sin obligarla a creer que TODO el ⏳ avisa.

Motivo para cambiar: que cambie qué minutos ⏳ se creen al entrenar.

En sencillo: a la GRU se le dice que los 30 minutos ⏳ son "viene crisis", pero quizá solo se nota en algunos. Es como estudiar con una hoja de
respuestas que tiene errores. Aquí, después de unas épocas, aprende solo con la mitad de los ⏳ de cada crisis que ella misma ve más claros.

Lo demás es idéntico a gru_mejor/entrenar.py (variante G): red, épocas, pasos, normalización y semillas. En el EXAMEN no cambia nada: se examinan
todos los minutos, dudosos o no. La calma siempre se cree.
"""

import numpy as np
import pandas as pd
import torch

from tfm_comun.linea_base.por_ronda import COLUMNAS_NOTA, tiempo_clip
from tfm_comun.prediccion.cuatro_ideas import parametros as P
from tfm_comun.prediccion.gru_mejor.parametros import SEMILLAS
from tfm_comun.red.clips.en_memoria import ClipsEnMemoria
from tfm_comun.red.clips.normalizar import medias_por_paciente
from tfm_comun.red.clips.reparto_final import filas_entrenar, filas_examinar
from tfm_comun.red.modelo import crear_red
from tfm_comun.red.por_nino.entrenar import puntuar, una_epoca
from tfm_comun.red.por_nino.parametros import ARQUITECTURA, DESDE_CERO, NORMALIZACION_RED
from tfm_comun.red.reproducibilidad import fijar_semillas


def creibles(notas, crisis, parte=P.CREIBLES):
    """Las posiciones de los ⏳ que se creen: de cada crisis, la parte con más nota (al menos uno)."""
    notas, crisis = np.asarray(notas), np.asarray(crisis)
    elegidos = []
    for c in pd.unique(crisis):
        suyos = np.flatnonzero(crisis == c)
        elegidos.append(suyos[np.argsort(-notas[suyos], kind='stable')[:max(1, int(np.ceil(parte * len(suyos))))]])
    return np.sort(np.concatenate(elegidos))


def _entrenar_una(datos, pre, crisis, calma, semilla, dispositivo, ajustes=DESDE_CERO):
    fijar_semillas(semilla)
    red, n = crear_red(16, 40, ARQUITECTURA).to(dispositivo), min(len(pre), len(calma))
    azar, generador = np.random.default_rng(semilla), torch.Generator().manual_seed(int(semilla))
    optimizador = torch.optim.AdamW(red.parameters(), lr=ajustes['lr'], weight_decay=ajustes['weight_decay'])
    for epoca in range(ajustes['epocas']):
        if epoca < P.EPOCAS_CON_TODO:
            positivos = azar.choice(pre, n, replace=False)
        else:                                                                         # los mismos pasos por época: los creíbles se repiten
            positivos = azar.choice(pre[creibles(puntuar(red, datos, pre), crisis)], n, replace=True)
        una_epoca(red, datos, np.concatenate([positivos, azar.choice(calma, n, replace=False)]), optimizador, ajustes['tamano_lote'], ajustes['reflejo'], generador)
    return red.eval()


def rondas_de_nino(reparto_nino, lfft, posicion, dispositivo, progreso=None, semillas=SEMILLAS):
    """(notas del examen, control) de todas las crisis de un niño. La nota es la media de las semillas."""
    notas, control = [], []
    grupos = list(reparto_nino.groupby('ronda'))
    for ronda, r in (grupos if progreso is None else progreso(grupos, desc='crisis', leave=False)):
        e, x = filas_entrenar(r).reset_index(drop=True), filas_examinar(r, papel='examen').reset_index(drop=True)
        lfft_e, lfft_x = (lfft[posicion.loc[d.id_clip].to_numpy()] for d in (e, x))
        medias = medias_por_paciente(lfft_e, e.patient.to_numpy())                    # solo del estudio
        datos = ClipsEnMemoria(np.concatenate([lfft_e, lfft_x]), pd.concat([e, x], ignore_index=True).assign(peso=1.0), 'preictal', NORMALIZACION_RED, dispositivo, medias=medias)
        es_pre = (e.clase == 'preictal').to_numpy()
        pre, calma, examen = np.flatnonzero(es_pre), np.flatnonzero(~es_pre), np.arange(len(e), len(e) + len(x))
        crisis = e.crisis_id.to_numpy()[es_pre]
        todas = np.stack([puntuar(_entrenar_una(datos, pre, crisis, calma, s, dispositivo), datos, examen) for s in semillas], axis=1)
        notas.append(x.assign(t_s=tiempo_clip(x), t_fin_tramo_s=x.t_fin_s, nota=todas.mean(axis=1))[COLUMNAS_NOTA])
        control.append({'ronda': ronda, 'redes': len(semillas), 'minutos_pre': len(pre), 'creibles': len(creibles(np.zeros(len(pre)), crisis)),
                        'examen_en_estudio': int(e.id_clip.isin(x.id_clip).sum())})
        del datos
    return pd.concat(notas, ignore_index=True), pd.DataFrame(control)
