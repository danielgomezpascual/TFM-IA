"""
Ajustar la red general a cada niño, ronda a ronda, y ponerle nota (🧒 CHB-MIT, F03.05.CHB).

Motivo para cambiar: que cambie cómo se ajusta la red a un niño o cómo se sacan sus notas de prueba.

Imagen: fase_03_prediccion/chbmit/img/ajustar_al_nino.png

En cada ronda de un niño (como XGBoost en F03.02.CHB):
    1. La media para normalizar sale SOLO de su estudio de esa ronda (sin etiquetas y sin el examen).
    2. EXAMEN: se copia la red general del niño (la de F03.04.CHB, que nunca le vio) y se afina unas pocas épocas con
       TODO su estudio de esa ronda. Esa red afinada pone nota al examen. Una vez por semilla; la nota es la media.
    3. NOTAS DE PRUEBA (minirrondas, como en F03.03.CHB): la red afinada ya ha visto todo el estudio, así que sus
       notas del estudio no valen para elegir la forma de alarmar. Por eso, para cada crisis del estudio, se copia
       otra vez la red general, se afina con el estudio SIN esa crisis y se pone nota a esa crisis (su ⏳ y su 💤).
    El examen no se toca en ningún paso: ni para afinar, ni para elegir, ni para normalizar.

Variante 'desde_cero': lo mismo, pero en vez de copiar la red general se empieza con una red nueva (DESDE_CERO). Sirve
para ver cuánto aporta haber aprendido antes de los demás niños.
"""

import copy

import numpy as np
import pandas as pd

from tfm_comun.linea_base.minirrondas import COLUMNAS_INTERNAS
from tfm_comun.linea_base.por_ronda import COLUMNAS_NOTA, tiempo_clip
from tfm_comun.red.clips.en_memoria import ClipsEnMemoria
from tfm_comun.red.clips.normalizar import medias_por_paciente
from tfm_comun.red.modelo import crear_red
from tfm_comun.red.por_nino.entrenar import entrenar_fijo, puntuar
from tfm_comun.red.por_nino.parametros import AJUSTE, ARQUITECTURA, DESDE_CERO, NORMALIZACION_RED
from tfm_comun.red.reproducibilidad import fijar_semillas

VARIANTES = {'ajustada': AJUSTE, 'desde_cero': DESDE_CERO}


def red_de_partida(variante, red_general, semilla, dispositivo):
    """La red con la que se empieza: una copia de la general ('ajustada') o una nueva ('desde_cero')."""
    fijar_semillas(semilla)
    if variante == 'ajustada':
        return copy.deepcopy(red_general)
    return crear_red(16, 40, ARQUITECTURA).to(dispositivo)


def notas_ajustadas_nino(redes_generales, lfft, posicion, examen, estudio, esquema, dispositivo, variante='ajustada',
                         semillas=None, minirrondas=True, clase_positiva='preictal', normalizacion=NORMALIZACION_RED,
                         crear_partida=None, ajustes=None, progreso=None):
    """Notas del examen y de las minirrondas de todas las rondas de un niño, con la red afinada a él.

    Parámetros:
        redes_generales: lista de redes generales del niño (una por semilla, F03.04.CHB). Con 'desde_cero' solo se usa
            su número (una red nueva por semilla).
        lfft, posicion: los clips del niño y la fila de cada id_clip. examen, estudio: de datos.filas_nino().
        variante: 'ajustada' o 'desde_cero'. semillas: una por red (por defecto 0, 1, 2...).
        minirrondas: False = solo el examen (más rápido; entonces no se puede elegir la forma de alarmar).
        crear_partida, ajustes: para otras redes (la DCRNN de F03.07.CHB). crear_partida(semilla) da la red con la que
            se empieza (nueva, o con el codificador preentrenado) y ajustes, cómo se afina. Si se dan, `variante` y
            `redes_generales` no se usan (redes_generales puede ser None) y hacen falta las semillas.
        progreso: opcional (tqdm) para ver el avance ronda a ronda.

    Devuelve: (notas, internas, control). notas: COLUMNAS_NOTA + nota_sd. internas: COLUMNAS_INTERNAS + nota_sd.
        control: una fila por ronda con cuántos clips del examen se usaron al afinar (tiene que ser 0) y cuántos
        modelos se entrenaron.
    """
    if crear_partida is None:
        ajustes = VARIANTES[variante]
        semillas = list(range(len(redes_generales))) if semillas is None else list(semillas)
        partidas = [lambda s, r=r: red_de_partida(variante, r, s, dispositivo) for r in redes_generales]
    else:
        assert ajustes is not None and semillas is not None, 'Con crear_partida hacen falta ajustes y semillas.'
        semillas = list(semillas)
        partidas = [crear_partida] * len(semillas)
    notas, internas, control = [], [], []
    grupos = list(examen.groupby('ronda'))
    for ronda, x in (grupos if progreso is None else progreso(grupos, leave=False, desc=f'{examen.patient.iloc[0]} · rondas')):
        e = estudio[estudio.ronda == ronda].reset_index(drop=True)
        if not len(e) or e.clase.nunique() < 2:
            continue
        # 1) Medias del niño (solo su estudio) y una caja con estudio + examen
        medias = medias_por_paciente(lfft[posicion.loc[e.id_clip].to_numpy()], e.patient.to_numpy())
        filas = pd.concat([e, x], ignore_index=True)
        datos = ClipsEnMemoria(lfft[posicion.loc[filas.id_clip].to_numpy()], filas, clase_positiva, normalizacion,
                               dispositivo, medias=medias)
        pos_estudio, pos_examen = np.arange(len(e)), np.arange(len(e), len(filas))
        solapes = int(e.id_clip.isin(x.id_clip).sum())
        # 2) Examen: afinar con todo el estudio, una vez por semilla
        todas = []
        for partida, semilla in zip(partidas, semillas):
            red = entrenar_fijo(partida(semilla), datos, pos_estudio, ajustes, semilla)
            todas.append(puntuar(red, datos, pos_examen))
        todas = np.stack(todas)
        notas.append(x.assign(esquema=esquema, t_s=tiempo_clip(x), t_fin_tramo_s=x.t_fin_s, nota=todas.mean(axis=0),
                              nota_sd=todas.std(axis=0))[COLUMNAS_NOTA + ['nota_sd']])
        modelos = len(semillas)
        # 3) Minirrondas: sin cada crisis del estudio, afinar y poner nota a esa crisis
        if minirrondas:
            for k in sorted(e.loc[e.clase == clase_positiva, 'pliegue'].unique()):
                fuera = (e.pliegue == k).to_numpy()
                dentro = pos_estudio[~fuera]
                if e.clase[~fuera].nunique() < 2:
                    continue
                prueba = []
                for partida, semilla in zip(partidas, semillas):
                    red = entrenar_fijo(partida(semilla), datos, dentro, ajustes, semilla)
                    prueba.append(puntuar(red, datos, pos_estudio[fuera]))
                prueba = np.stack(prueba)
                d = e[fuera]
                internas.append(d.assign(esquema=esquema, pliegue_interno=int(k), pieza=d.id_tramo + '_' + d.desde_s.astype(str),
                                         t_s=tiempo_clip(d), nota=prueba.mean(axis=0), nota_sd=prueba.std(axis=0))
                                [COLUMNAS_INTERNAS + ['nota_sd']])
                modelos += len(semillas)
        control.append({'patient': x.patient.iloc[0], 'ronda': ronda, 'clips_estudio': len(e), 'clips_examen': len(x),
                        'examen_al_afinar': solapes, 'modelos': modelos})
        del datos
    vacia_n, vacia_i = pd.DataFrame(columns=COLUMNAS_NOTA + ['nota_sd']), pd.DataFrame(columns=COLUMNAS_INTERNAS + ['nota_sd'])
    return (pd.concat(notas, ignore_index=True) if notas else vacia_n,
            pd.concat(internas, ignore_index=True) if internas else vacia_i, pd.DataFrame(control))
