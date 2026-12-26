"""
Todas las variantes de la GRU en cada crisis de un niño, con diez semillas.

Motivo para cambiar: que cambie cómo se entrena una variante o qué se guarda.

La red, las épocas y el tamaño de los pasos son los de F03.05.CHB y F03.17.CHB. En cada época se cogen al azar tantos ⏳ como clips ⏳ hay sin
solapar, y otros tantos de calma: así las variantes entrenan los mismos pasos, y lo único que cambia es qué ejemplos ven y cuánto cuentan.
"""

import hashlib
import json

import numpy as np
import pandas as pd
import torch

from tfm_comun.linea_base.por_ronda import COLUMNAS_NOTA, tiempo_clip
from tfm_comun.prediccion.gru_mejor import parametros as P
from tfm_comun.prediccion.gru_mejor.ejemplos import pesos, solapar
from tfm_comun.red.clips.en_memoria import ClipsEnMemoria
from tfm_comun.red.clips.normalizar import medias_por_paciente
from tfm_comun.red.clips.reparto_final import filas_entrenar, filas_examinar
from tfm_comun.red.modelo import crear_red
from tfm_comun.red.por_nino.entrenar import puntuar, una_epoca
from tfm_comun.red.por_nino.parametros import ARQUITECTURA, DESDE_CERO, NORMALIZACION_RED
from tfm_comun.red.reproducibilidad import fijar_semillas


def _entrenar_una(datos, pre, calma, n, semilla, dispositivo, ajustes=DESDE_CERO):
    fijar_semillas(semilla)
    red = crear_red(16, 40, ARQUITECTURA).to(dispositivo)
    azar, generador = np.random.default_rng(semilla), torch.Generator().manual_seed(int(semilla))
    optimizador = torch.optim.AdamW(red.parameters(), lr=ajustes['lr'], weight_decay=ajustes['weight_decay'])
    for _ in range(ajustes['epocas']):
        posiciones = np.concatenate([azar.choice(pre, n, replace=False), azar.choice(calma, n, replace=False)])
        una_epoca(red, datos, posiciones, optimizador, ajustes['tamano_lote'], ajustes['reflejo'], generador)
    return red.eval()


def rondas_de_nino(reparto_nino, lfft, posicion, dispositivo, progreso=None, variantes=P.VARIANTES, semillas=P.SEMILLAS):
    """Las notas del examen de todas las crisis de un niño (una columna por semilla y su media) y una fila de control por crisis y variante.

    reparto_nino: de justo.examen.reparto_vecino(). lfft, posicion: los clips del niño y la fila de cada id_clip.
    variantes, semillas: las de F03.18.CHB, o solo algunas (F03.19.CHB entrena solo G; F03.20.CHB, además, con tres semillas para practicar).
    """
    notas, control = [], []
    grupos = list(reparto_nino.groupby('ronda'))
    for ronda, r in (grupos if progreso is None else progreso(grupos, desc='crisis', leave=False)):
        e = filas_entrenar(r).reset_index(drop=True)
        x = filas_examinar(r, papel='examen').reset_index(drop=True)
        lfft_e, lfft_x = (lfft[posicion.loc[d.id_clip].to_numpy()] for d in (e, x))
        medias = medias_por_paciente(lfft_e, e.patient.to_numpy())                       # solo del estudio
        es_pre = (e.clase == 'preictal').to_numpy()
        mas, lfft_mas = solapar(e[es_pre], lfft_e[es_pre])
        filas = pd.concat([e, mas, x], ignore_index=True).assign(peso=1.0)
        datos = ClipsEnMemoria(np.concatenate([lfft_e, lfft_mas, lfft_x]), filas, 'preictal', NORMALIZACION_RED, dispositivo, medias=medias)
        peso_igual, peso_cerca = datos.w.clone(), torch.as_tensor(pesos(filas), dtype=torch.float32).to(datos.w.device)
        pre, calma = np.flatnonzero(es_pre), np.flatnonzero(~es_pre)
        pre_mas = np.concatenate([pre, np.arange(len(e), len(e) + len(mas))])
        examen, n = np.arange(len(e) + len(mas), len(filas)), min(len(pre), len(calma))
        for variante, (con_mas, con_peso) in variantes.items():
            datos.w = peso_cerca if con_peso else peso_igual
            todas = np.stack([puntuar(_entrenar_una(datos, pre_mas if con_mas else pre, calma, n, s, dispositivo), datos, examen) for s in semillas], axis=1)
            fila = x.assign(esquema=r.esquema.iloc[0], t_s=tiempo_clip(x), t_fin_tramo_s=x.t_fin_s, nota=todas.mean(axis=1))[COLUMNAS_NOTA]
            notas.append(pd.concat([fila, pd.DataFrame(todas, columns=[f'nota_{s}' for s in semillas])], axis=1).assign(variante=variante))
            control.append({'ronda': ronda, 'variante': variante, 'pre_distintos': len(pre_mas if con_mas else pre), 'calma_distintos': len(calma), 'por_epoca_y_clase': n,
                            'redes': len(semillas), 'examen_en_estudio': int(e.id_clip.isin(x.id_clip).sum())})
        del datos
    return pd.concat(notas, ignore_index=True), pd.DataFrame(control)


def huella(reparto_nino, variantes=P.VARIANTES, semillas=P.SEMILLAS):
    """Un código que cambia si cambian el examen o los ajustes: lo guardado con otra huella no se usa."""
    texto = json.dumps([DESDE_CERO, ARQUITECTURA, NORMALIZACION_RED, variantes, semillas, P.SALTO_S, P.PESO_LEJOS, P.PESO_CERCA], sort_keys=True, default=str)
    texto += str(int(pd.util.hash_pandas_object(reparto_nino[['ronda', 'papel', 'id_clip']].astype(str), index=False).sum()))
    return hashlib.md5(texto.encode()).hexdigest()[:10]
