"""
La fuga del preentreno en los pliegues de 🏥 TUSZ (F04.05.TUSZ): qué pacientes vio ya el codificador de F02.08.

Motivo para cambiar: que cambie con qué clips se preentrena o cómo se separan los pacientes ya vistos.

En sencillo: el preentreno (F02.08) aprendió "cómo se mueve el EEG" con clips de 🔵 train, SIN etiquetas. Los pliegues
examinan pacientes de 🔵 train y de 🟡 dev, así que en los pliegues la red preentrenada examina pacientes cuyo EEG ya
había visto (aunque nunca supo si tenían crisis). Es una fuga pequeña, pero podría darle ventaja.
Para comprobarlo, además de la cifra normal de los pliegues, se da la cifra solo con los pacientes que el preentreno
NO vio (en la práctica, los de 🟡 dev). Si la ventaja del preentreno desaparece ahí, no nos fiamos de ella.
🟡 dev está limpio: el preentreno no usó ninguno de sus pacientes.
"""

import pandas as pd

from tfm_comun.red.preentreno_clips.almacen import RUTA_PREENTRENO

RUTA_CLIPS_PREENTRENO = RUTA_PREENTRENO / 'clips_preentreno.csv'


def pacientes_preentreno(ruta=RUTA_CLIPS_PREENTRENO):
    """Los pacientes cuyos clips usó el preentreno (para aprender o para validar: los dos cuentan como vistos)."""
    assert ruta.exists(), f'No encuentro {ruta}. Ejecuta antes F02.08 (fase_02_preparacion/08_preentreno_dcrnn.ipynb).'
    return set(pd.read_csv(ruta, usecols=['patient']).patient)


def sin_vistos(notas, vistos):
    """Las notas de los pacientes que el preentreno no vio."""
    return notas[~notas.patient.isin(vistos)]
