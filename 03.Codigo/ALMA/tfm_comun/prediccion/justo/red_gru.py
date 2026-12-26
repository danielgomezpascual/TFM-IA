"""
La GRU de F03.05.CHB (desde cero), pero con mucha más calma: en cada época ve todos los ⏳ y la misma cantidad de calma, elegida al azar.

Motivo para cambiar: que cambie cómo se entrena la GRU en el examen justo.

En sencillo: antes estudiaba siempre las mismas pocas páginas de calma y se las aprendía de memoria. Ahora, en cada vuelta, le tocan otras.
La red, las épocas y el tamaño de los pasos son los de F03.05.CHB: no se ha elegido nada mirando este examen.
"""

import hashlib
import json

import numpy as np
import pandas as pd
import torch

from tfm_comun.linea_base.por_ronda import COLUMNAS_NOTA, tiempo_clip
from tfm_comun.prediccion.justo import parametros as P
from tfm_comun.red.clips.en_memoria import ClipsEnMemoria
from tfm_comun.red.clips.normalizar import medias_por_paciente
from tfm_comun.red.clips.reparto_final import filas_entrenar, filas_examinar
from tfm_comun.red.modelo import crear_red
from tfm_comun.red.por_nino.entrenar import puntuar, una_epoca
from tfm_comun.red.por_nino.parametros import ARQUITECTURA, DESDE_CERO, NORMALIZACION_RED
from tfm_comun.red.reproducibilidad import fijar_semillas


def entrenar_equilibrada(datos, pre, calma, semilla, dispositivo, ajustes=DESDE_CERO):
    """Una GRU nueva. En cada época: todos los ⏳ y otros tantos minutos de calma al azar."""
    fijar_semillas(semilla)
    red = crear_red(16, 40, ARQUITECTURA).to(dispositivo)
    azar, generador = np.random.default_rng(semilla), torch.Generator().manual_seed(int(semilla))
    optimizador = torch.optim.AdamW(red.parameters(), lr=ajustes['lr'], weight_decay=ajustes['weight_decay'])
    n = min(len(pre), len(calma))
    for _ in range(ajustes['epocas']):
        posiciones = np.concatenate([azar.choice(pre, n, replace=False), azar.choice(calma, n, replace=False)])
        una_epoca(red, datos, posiciones, optimizador, ajustes['tamano_lote'], ajustes['reflejo'], generador)
    return red.eval()


def rondas_de_nino(reparto_nino, lfft, posicion, dispositivo, progreso=None):
    """Las notas del examen de todas las rondas de un niño (media de las semillas) y una fila por ronda con lo estudiado.

    reparto_nino: de examen.reparto_vecino(). lfft, posicion: los clips del niño y la fila de cada id_clip.
    """
    notas, control = [], []
    grupos = list(reparto_nino.groupby('ronda'))
    for ronda, r in (grupos if progreso is None else progreso(grupos, desc='rondas', leave=False)):
        e = filas_entrenar(r).assign(peso=1.0).reset_index(drop=True)          # todos pesan igual: ya van a partes iguales
        x = filas_examinar(r, papel='examen').reset_index(drop=True)
        medias = medias_por_paciente(lfft[posicion.loc[e.id_clip].to_numpy()], e.patient.to_numpy())      # solo del estudio
        filas = pd.concat([e, x], ignore_index=True)
        datos = ClipsEnMemoria(lfft[posicion.loc[filas.id_clip].to_numpy()], filas, 'preictal', NORMALIZACION_RED, dispositivo, medias=medias)
        es_pre = (e.clase == 'preictal').to_numpy()
        pre, calma, examen = np.flatnonzero(es_pre), np.flatnonzero(~es_pre), np.arange(len(e), len(filas))
        nota = np.mean([puntuar(entrenar_equilibrada(datos, pre, calma, s, dispositivo), datos, examen) for s in P.SEMILLAS], axis=0)
        notas.append(x.assign(esquema=P.ESQUEMA, t_s=tiempo_clip(x), t_fin_tramo_s=x.t_fin_s, nota=nota)[COLUMNAS_NOTA])
        control.append({'ronda': ronda, 'clips_pre': len(pre), 'clips_calma': len(calma), 'redes': len(P.SEMILLAS),
                        'examen_en_estudio': int(e.id_clip.isin(x.id_clip).sum())})
        del datos
    return pd.concat(notas, ignore_index=True), pd.DataFrame(control)


def huella(reparto_nino, normal=None):
    """Un código que cambia si cambian el examen, los ajustes o lo que se resta: lo guardado con otra huella no se usa."""
    texto = json.dumps([DESDE_CERO, ARQUITECTURA, NORMALIZACION_RED, list(P.SEMILLAS)], sort_keys=True, default=str)
    texto += str(int(pd.util.hash_pandas_object(reparto_nino[['ronda', 'papel', 'id_clip']].astype(str), index=False).sum()))
    if normal is not None:
        texto += hashlib.md5(np.nan_to_num(normal).round(4).tobytes()).hexdigest()
    return hashlib.md5(texto.encode()).hexdigest()[:10]
