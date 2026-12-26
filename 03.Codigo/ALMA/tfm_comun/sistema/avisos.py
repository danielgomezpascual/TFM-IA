"""
Lo que el sistema tiene que advertir en cada caso.

Motivo para cambiar: que cambie lo que se sabe (o no se sabe) de los modelos.

Cada aviso: a qué pieza afecta y una frase. Los de tipo IMPIDE explican por qué una pieza no ha contestado.
"""

import pandas as pd

from tfm_comun.sistema.piezas import CORPUS_CLASIFICACION, CORPUS_DETECCION
from tfm_comun.visual.iconos import con_corpus

IMPIDE, OJO = '⛔ no contesta', '⚠️ ojo'
GENERAL, PREDICCION, DETECCION, CLASIFICACION = 'todo', '⏳ predicción', '⚡ detección', '🏷️ clasificación'


class Avisos:
    """La lista de avisos de una ejecución, sin repetidos."""

    def __init__(self):
        self.filas = []

    def poner(self, clase, pieza, texto):
        if (clase, pieza, texto) not in self.filas:
            self.filas.append((clase, pieza, texto))

    def tabla(self):
        return pd.DataFrame(self.filas, columns=['clase', 'pieza', 'aviso'])


def de_la_entrada(avisos, entrada):
    """Lo que se sabe solo con mirar el EDF."""
    avisos.poner(OJO, GENERAL, 'No es un producto médico: es un trabajo de fin de máster y no sirve para decidir nada sobre un paciente.')
    if entrada.formato is None:
        avisos.poner(IMPIDE, GENERAL, 'No se reconocen los canales de este EDF: no se puede formar ninguno de los 16 canales comunes.')
        return
    if entrada.faltan:
        avisos.poner(IMPIDE, GENERAL, f'No se pueden formar {len(entrada.faltan)} de los 16 canales: {", ".join(entrada.faltan)}. No se inventan: se dibujan los demás y no se pregunta a ningún modelo.')
    if not entrada.conocido:
        avisos.poner(OJO, GENERAL, 'El fichero no se llama como los de TUSZ ni los de CHB-MIT: si viene de otro sitio, no se sabe cómo funciona ningún modelo con él.')


def del_corpus(avisos, entrada, pieza):
    """El detector y el clasificador, según de qué corpus venga el EDF."""
    propio = CORPUS_DETECCION if pieza == DETECCION else CORPUS_CLASIFICACION
    if entrada.corpus != propio:
        avisos.poner(OJO, pieza, f'Se examinó solo en {con_corpus(propio)}. Con un EEG de {con_corpus(entrada.corpus)} no se sabe cómo funciona.')
    elif {'train', 'dev'} & set(entrada.ruta.parts):
        avisos.poner(OJO, pieza, 'Este paciente es de los que se usaron para aprender: que acierte aquí no demuestra nada.')


def del_tipo_desde_detector(avisos):
    avisos.poner(OJO, CLASIFICACION, 'El inicio lo marca el detector y no el neurólogo: así el tipo acierta menos.')
    avisos.poner(OJO, CLASIFICACION, 'Si la alarma es falsa, también sale un tipo (casi siempre focal).')
    avisos.poner(OJO, GENERAL, 'Detectar y clasificar seguidos se enseña, pero no se ha medido de principio a fin: no tiene nota.')


def del_modelo_personal(avisos, paciente, examinada):
    avisos.poner(OJO, PREDICCION, f'El modelo de {paciente} ha estudiado todas sus crisis: que acierte en estos ficheros no demuestra nada.')
    if examinada is not True:
        porque = 'su receta no se examinó' if examinada is False else 'no encuentro si su receta se examinó'
        avisos.poner(OJO, PREDICCION, f'{paciente} tiene modelo, pero {porque}: no se sabe si funciona.')
