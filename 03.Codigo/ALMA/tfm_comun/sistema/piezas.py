"""
Los tres modelos del TFM, cada uno detrás de una función que devuelve su JSON (respuesta/formulario.py), sea cual sea el corpus del EDF.

Motivo para cambiar: que cambie cómo se pregunta a uno de los modelos.

Con un EDF de SU corpus, cada modelo usa su lectura de siempre: contesta exactamente lo mismo que por separado.
Con un EDF del OTRO corpus, la señal la prepara lectura.py y se le da ya hecha.
    ⏳ predecir()     F03.27.CHB   el modelo personal del paciente, si tiene
    ⚡ detectar()     F04.25.TUSZ  las crisis que encuentra
    🏷️ clasificar()   F05.33.TUSZ  el tipo de la crisis que empieza en cada segundo
Aquí no se decide nada: cada modelo rellena su JSON con responder(). Ningún modelo se cambia ni se reentrena.
"""

from pathlib import Path

import pandas as pd

from tfm_comun.clasificacion.clasificador import CLIP_S as CLIP_TIPO_S
from tfm_comun.prediccion.personal.registro import buscar, versiones
from tfm_comun.sistema.lectura import leer_clips, leer_senal

CORPUS_DETECCION = CORPUS_CLASIFICACION = 'tusz'
CORPUS_PREDICCION = 'chbmit'
PROPIA, COMUN = 'la suya', 'la común (lectura.py)'


def lectura_usada(entrada, corpus_del_modelo):
    """Por dónde entra el EDF en un modelo: por su lectura de siempre o por la común."""
    return PROPIA if entrada.corpus == corpus_del_modelo and not entrada.quitados else COMUN


# ── ⚡ Detección ───────────────────────────────────────────────────────────────────────────────────────────────────────

def detectar(detector, entrada, senal=None):
    """(JSON, línea de tiempo) de un EDF. senal: la del EDF entero, si ya está leída (solo se usa con la lectura común)."""
    if lectura_usada(entrada, CORPUS_DETECCION) == PROPIA:
        return detector.responder_con_linea(entrada.ruta)
    return detector.responder_con_linea(entrada.ruta, leer_senal(entrada)[0] if senal is None else senal)


# ── 🏷️ Clasificación ──────────────────────────────────────────────────────────────────────────────────────────────────

def clasificar(clasificador, entrada, inicios):
    """El JSON del clasificador: una ficha por cada segundo pedido, en el mismo orden."""
    if lectura_usada(entrada, CORPUS_CLASIFICACION) == PROPIA:
        return clasificador.responder(entrada.ruta, inicios)
    return clasificador.responder(entrada.ruta, inicios, leer=lambda segundo: leer_clips(entrada, [segundo], CLIP_TIPO_S))


# ── ⏳ Predicción ──────────────────────────────────────────────────────────────────────────────────────────────────────

def modelo_personal(carpeta, entrada, dispositivo):
    """(modelo, versión) del paciente del EDF, o (None, None) si no tiene."""
    suyas = versiones(carpeta, entrada.paciente)
    return (buscar(carpeta, entrada.paciente, dispositivo), suyas[-1].name) if suyas else (None, None)


def predecir(modelo, entrada):
    """(JSON, línea de tiempo). Solo con EDF de su corpus: es la única lectura con la que se ha probado."""
    assert lectura_usada(entrada, CORPUS_PREDICCION) == PROPIA, 'La predicción solo lee EDF de CHB-MIT.'
    return modelo.responder_con_linea(entrada.ruta)


def receta_examinada(carpeta, paciente):
    """True / False: si la receta de ese paciente se examinó (F03.24.CHB, según el registro de F03.27.CHB). None si no hay registro."""
    registro = Path(carpeta).parent / 'registro_chbmit.csv'
    if not registro.exists():
        return None
    t = pd.read_csv(registro).set_index('niño')
    return bool(t.loc[paciente, 'crisis examinadas (F03.24)'] > 0) if paciente in t.index else None
