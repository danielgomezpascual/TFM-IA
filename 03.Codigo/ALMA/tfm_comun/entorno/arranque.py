"""
Arranque común de los notebooks del TFM: lo que todos hacen igual al empezar, en una sola llamada.

Motivo para cambiar: que cambie lo que se prepara al empezar un notebook (requisitos, versiones, semillas, cronómetro)
o cómo se comprueba qué datos de notebooks anteriores hay.

En sencillo: antes cada notebook repetía lo mismo al principio (comprobar librerías, enseñar versiones, apuntar la hora
de inicio). Eso no aporta nada a lo que explica cada notebook, así que va aquí:

    versiones_usadas, CRONOMETRO = preparar_notebook(REQUISITOS_..., ['numpy', 'pandas', 'torch'])
    ...
    print(CRONOMETRO.texto())          # al final: "Este notebook ha tardado 12,3 min"

Lo PROPIO de cada notebook (sus imports de tfm_comun) se sigue escribiendo en el notebook, a la vista, para que se vea
de dónde sale cada cosa. Primer notebook que lo usa: F03.12.TUSZ (2026-12-06).

entradas_disponibles() enseña, al principio, qué datos necesita el notebook, de qué notebook salen y si ya están.
"""

import importlib
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
from IPython.display import display

from tfm_comun.entorno.requisitos import comprobar_requisitos
from tfm_comun.entorno.versiones import mostrar_versiones

SEMILLA = 42


class Cronometro:
    """Cuánto lleva un notebook en marcha. Se crea al empezar (preparar_notebook) y se consulta al final."""

    def __init__(self):
        self.inicio = time.perf_counter()

    def minutos(self):
        """Minutos desde que se creó."""
        return (time.perf_counter() - self.inicio) / 60

    def texto(self):
        """'Este notebook ha tardado 12,3 min' (con coma decimal)."""
        return f'Este notebook ha tardado {self.minutos():.1f} min'.replace('.', ',')


def preparar_notebook(requisitos, librerias, semilla=SEMILLA):
    """Lo común al empezar: requisitos (instala lo que falte), versiones, semillas y cronómetro.

    Parámetros:
        requisitos: un diccionario de entorno/requisitos.py (p. ej. REQUISITOS_FASE_03_CONTINUO_TUSZ).
        librerias: nombres de las librerías cuya versión se enseña y se guarda (p. ej. ['numpy', 'pandas']).
        semilla: para random y numpy (las redes fijan la suya al entrenar).
    Devuelve: (versiones, cronometro): el diccionario de versiones (para configuracion.json) y un Cronometro.
    """
    cronometro = Cronometro()
    comprobar_requisitos(requisitos)
    modulos = [importlib.import_module(nombre) for nombre in librerias]
    versiones = mostrar_versiones(*modulos)
    random.seed(semilla)
    np.random.seed(semilla)
    return versiones, cronometro


def entradas_disponibles(entradas):
    """Tabla con los datos que necesita el notebook: qué es, de qué notebook sale, para qué y si ya está en disco.

    Parámetros:
        entradas: lista de (ruta, notebook, para_que). ruta: fichero o carpeta.
    Devuelve: True si están todas. Enseña la tabla; si falta alguna, dice qué notebook ejecutar antes.
    """
    filas = []
    for ruta, notebook, para_que in entradas:
        ruta = Path(ruta)
        filas.append({'dato': ruta.name, 'sale de': notebook, 'para qué': para_que,
                      'estado': '✅ disponible' if ruta.exists() else '❌ falta'})
    tabla = pd.DataFrame(filas)          # sin índice por nombre: varios notebooks guardan ficheros con el mismo nombre
    display(tabla.style.hide(axis='index').set_properties(**{'text-align': 'left'}))
    faltan = tabla[tabla.estado != '✅ disponible']
    if len(faltan):
        print('Faltan datos: ejecuta antes ' + ', '.join(sorted(set(faltan['sale de']))) + '.')
    return faltan.empty
