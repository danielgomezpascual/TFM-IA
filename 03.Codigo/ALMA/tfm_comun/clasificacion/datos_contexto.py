"""Dónde se guardan los datos de clasificación hechos con los clips nuevos de la Fase 2 (F05.01.TUSZ).

Motivo para cambiar: que cambien las carpetas o los nombres de estos datos.

Van en una carpeta PROPIA (01_datos_contexto). La de antes (01_datos, del 2026-12-04) no se toca: de ella salen los
resultados de F05.02-F05.09.TUSZ que ya están en la memoria, incluida la nota de 🟢 eval.
"""

from tfm_comun.entorno.rutas import carpeta_corpus

CARPETA_DATOS_CONTEXTO = '01_datos_contexto'


def carpeta_datos_contexto(corpus='tusz'):
    """outputs/fase_05_clasificacion/<corpus>/01_datos_contexto"""
    return carpeta_corpus(5, corpus) / CARPETA_DATOS_CONTEXTO


def ruta_crisis_contexto(corpus='tusz'):
    """Una fila por crisis, con su clase y el clip de su inicio."""
    return carpeta_datos_contexto(corpus) / f'crisis_clasificacion_{corpus}.csv'


def ruta_clips_contexto(corpus='tusz'):
    """Todos los clips de esas crisis (uno cada 2 s)."""
    return carpeta_datos_contexto(corpus) / f'clips_clasificacion_{corpus}.csv'
