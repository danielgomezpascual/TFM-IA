"""Dónde se guarda la nota de partida de la Fase 5 (F05.10.TUSZ), con la que se comparan todas las mejoras.

Motivo para cambiar: que cambie dónde se guarda o cómo se lee la nota de partida.
"""

import pandas as pd

from tfm_comun.entorno.rutas import carpeta_corpus

CARPETA_NOTA_PARTIDA = '10_nota_partida'
CLIP_INICIO, CLIP_DESPLAZADOS = 'inicio', 'desplazados'      # los dos exámenes de la regla de mejora


def carpeta_nota_partida(corpus='tusz'):
    """outputs/fase_05_clasificacion/<corpus>/10_nota_partida"""
    return carpeta_corpus(5, corpus) / CARPETA_NOTA_PARTIDA


def ruta_notas_partida(corpus='tusz'):
    return carpeta_nota_partida(corpus) / f'notas_partida_{corpus}.csv'


def leer_nota_partida(clip, corpus='tusz'):
    """Las notas de partida del modelo vigente con un tipo de clip: CLIP_INICIO o CLIP_DESPLAZADOS."""
    ruta = ruta_notas_partida(corpus)
    assert ruta.exists(), f'No encuentro {ruta}. Ejecuta antes F05.10.TUSZ.'
    notas = pd.read_csv(ruta, low_memory=False)
    return notas[notas['clip'] == clip].reset_index(drop=True)
