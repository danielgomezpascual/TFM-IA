"""Leer reparto_final_<corpus>.csv (F02.06) y elegir las filas para entrenar o para examinar.

Motivo para cambiar: que cambie qué columnas del reparto final dicen qué se entrena y qué se examina.

Las reglas son las de F02.06 (tabla de §2.4 en 🏥 TUSZ y §2.5 en 🧒 CHB-MIT):
    - ENTRENAR: filas con entrenar y peso_entreno > 0. Se usan peso_entreno y segundos_entreno.
    - EXAMINAR: filas con usar. Todas pesan lo mismo y se usan segundos_validos (el examen es la vida real).
"""

import pandas as pd

from tfm_comun.entorno.rutas import carpeta_corpus

CLASE_POSITIVA = {'tusz': 'ictal', 'chbmit': 'preictal'}   # lo que se detecta (🏥 TUSZ) o se predice (🧒 CHB-MIT)


def ruta_reparto_final(corpus):
    """outputs/fase_02_preparacion/<corpus>/06_listo_red/reparto_final_<corpus>.csv"""
    return carpeta_corpus(2, corpus) / '06_listo_red' / f'reparto_final_{corpus}.csv'


def leer_reparto_final(corpus):
    """El reparto final de un corpus. Si falta, dice qué notebook ejecutar."""
    ruta = ruta_reparto_final(corpus)
    nombre = {'tusz': 'TUSZ', 'chbmit': 'CHB'}[corpus]
    assert ruta.exists(), f'No encuentro {ruta}. Ejecuta antes F02.06.{nombre} (fase_02_preparacion/{corpus}/06_listo_para_red_{corpus}.ipynb).'
    return pd.read_csv(ruta, low_memory=False)


def filtrar(reparto, **condiciones):
    """Filas que cumplen todas las condiciones columna = valor (o columna en lista). filtrar(r, split='train')."""
    mascara = pd.Series(True, index=reparto.index)
    for columna, valor in condiciones.items():
        mascara &= reparto[columna].isin(valor) if isinstance(valor, (list, tuple, set)) else reparto[columna].eq(valor)
    return reparto[mascara]


def filas_entrenar(reparto, **condiciones):
    """Las filas para ENTRENAR (entrenar y peso > 0) que cumplen las condiciones. Columnas 'peso' y 'segundos' listas."""
    f = filtrar(reparto[reparto.entrenar & (reparto.peso_entreno > 0)], **condiciones)
    return f.assign(peso=f.peso_entreno, segundos=f.segundos_entreno)


def filas_examinar(reparto, **condiciones):
    """Las filas para EXAMINAR (usar) que cumplen las condiciones. Peso 1 y segundos_validos (sin recortar)."""
    f = filtrar(reparto[reparto.usar], **condiciones)
    return f.assign(peso=1.0, segundos=f.segundos_validos)


def muestra(filas, n=None, semilla=42):
    """Para probar rápido: n filas al azar (siempre las mismas con la misma semilla), en su orden. None = todas."""
    if not n or len(filas) <= n:
        return filas
    return filas.sample(n, random_state=semilla).sort_index()
