"""
Las notas de la red general en un niño (🧒 CHB-MIT, F03.04.CHB): las del EXAMEN de cada ronda y las de su ESTUDIO.

Motivo para cambiar: que cambie cómo se pone nota a un niño o qué se guarda de cada nota.

Imagen: fase_03_prediccion/chbmit/img/una_red_por_nino.png

En cada ronda del niño:
    1. Su media para normalizar ('paciente') sale SOLO de los clips de su ESTUDIO de esa ronda: sin etiquetas y sin
       el examen. Es como calibrar una báscula con lo que ya se conoce del niño.
    2. Cada red general de su grupo (una por semilla) pone nota a los clips del examen y del estudio. La nota es
       la MEDIA de las semillas; también se guarda cuánto discrepan (nota_sd).
    3. EXAMEN -> notas con las mismas columnas que las de XGBoost (linea_base/por_ronda.py: COLUMNAS_NOTA). Así
       pasan sin cambios por las alarmas, el azar y las cuatro formas de alarmar.
    4. ESTUDIO -> "notas de prueba" con las columnas de las minirrondas (linea_base/minirrondas.py:
       COLUMNAS_INTERNAS). En XGBoost hacía falta un modelo por crisis dejada fuera; aquí no: la red general no ha
       visto a este niño, así que todas sus notas del estudio ya son "en frío". Con ellas se elige la forma de alarmar
       de cada ronda (eleccion_alarma.py), igual que en F03.03.CHB.
"""

import numpy as np
import pandas as pd

from tfm_comun.linea_base.minirrondas import COLUMNAS_INTERNAS
from tfm_comun.linea_base.por_ronda import COLUMNAS_NOTA, tiempo_clip
from tfm_comun.red.clips.en_memoria import ClipsEnMemoria
from tfm_comun.red.clips.normalizar import medias_por_paciente
from tfm_comun.red.por_nino.entrenar import puntuar
from tfm_comun.red.por_nino.parametros import NORMALIZACION_RED


def notas_nino(redes, lfft, posicion, examen, estudio, esquema, dispositivo, clase_positiva='preictal',
               normalizacion=NORMALIZACION_RED):
    """Notas del examen y del estudio de todas las rondas de un niño.

    Parámetros:
        redes: lista de redes (una por semilla) que no han visto a este niño.
        lfft: clips del niño (n, pasos, 16, 40) sin normalizar; posicion: Serie {id_clip: fila de lfft}.
        examen, estudio: de datos.filas_nino(). esquema: 'deja_una_fuera'.

    Devuelve: (notas, internas). notas: COLUMNAS_NOTA + nota_sd. internas: COLUMNAS_INTERNAS + nota_sd.
    """
    notas, internas = [], []
    for ronda, x in examen.groupby('ronda'):
        e = estudio[estudio.ronda == ronda]
        if not len(e):
            continue
        # 1) La media del niño, solo con su estudio de esta ronda
        lfft_e = lfft[posicion.loc[e.id_clip].to_numpy()]
        medias = medias_por_paciente(lfft_e, e.patient.to_numpy())
        # 2) Notas de cada semilla, examen y estudio juntos
        filas = pd.concat([x, e], ignore_index=True)
        datos = ClipsEnMemoria(lfft[posicion.loc[filas.id_clip].to_numpy()], filas, clase_positiva, normalizacion,
                               dispositivo, medias=medias)
        todas = np.stack([puntuar(red, datos, np.arange(len(filas))) for red in redes])
        nota, sd = todas.mean(axis=0), todas.std(axis=0)
        nx, ne = nota[:len(x)], nota[len(x):]
        # 3) Examen, con las columnas de XGBoost
        notas.append(x.assign(esquema=esquema, t_s=tiempo_clip(x), t_fin_tramo_s=x.t_fin_s, nota=nx,
                              nota_sd=sd[:len(x)])[COLUMNAS_NOTA + ['nota_sd']])
        # 4) Estudio, con las columnas de las minirrondas (la crisis "fuera" es la de su pliegue)
        e = e.assign(esquema=esquema, pliegue_interno=e.pliegue, pieza=e.id_tramo + '_' + e.desde_s.astype(str),
                     t_s=tiempo_clip(e), nota=ne, nota_sd=sd[len(x):])
        pliegues_pre = set(e.loc[e.clase == clase_positiva, 'pliegue'])
        internas.append(e[e.pliegue.isin(pliegues_pre)][COLUMNAS_INTERNAS + ['nota_sd']])
        del datos
    vacia_n, vacia_i = pd.DataFrame(columns=COLUMNAS_NOTA + ['nota_sd']), pd.DataFrame(columns=COLUMNAS_INTERNAS + ['nota_sd'])
    return (pd.concat(notas, ignore_index=True) if notas else vacia_n,
            pd.concat(internas, ignore_index=True) if internas else vacia_i)
