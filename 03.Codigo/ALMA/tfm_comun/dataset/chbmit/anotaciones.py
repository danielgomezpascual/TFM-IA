"""
Crisis de un fichero de 🧒 CHB-MIT (mismas funciones que tusz/anotaciones.py).

Motivo para cambiar: que cambie de dónde salen las crisis de un fichero o cómo se devuelven.
Las crisis salen del resumen del paciente (resumen.py). CHB-MIT no anota el tipo de crisis:
todas salen como 'seiz' (⬛ seiz en la convención de iconos del TFM).
"""

from pathlib import Path

import mne
import pandas as pd

from tfm_comun.dataset.chbmit.ficheros import paciente_de
from tfm_comun.dataset.chbmit.resumen import crisis_paciente

TIPO_SIN_ANOTAR = 'seiz'


def crisis_del_fichero(ruta_edf):
    """Lista las crisis de un fichero con su inicio, fin, tipo y duración (como en TUSZ).

    Parámetros:
        ruta_edf: ruta del .edf (o solo su nombre, 'chb01_03').

    Devuelve:
        DataFrame con una fila por crisis: inicio_s, fin_s, tipo ('seiz'), duracion_s.
    """
    fichero = Path(ruta_edf).stem
    todas = crisis_paciente(paciente_de(fichero))
    crisis = todas[todas.file == fichero][['inicio_s', 'fin_s', 'duracion_s']].reset_index(drop=True)
    crisis.insert(2, 'tipo', TIPO_SIN_ANOTAR)
    return crisis


def a_anotaciones_mne(crisis):
    """Convierte la tabla de crisis_del_fichero() en anotaciones de MNE (una por crisis).

    Sirve para pegarlas a un Raw (raw.set_annotations(...)) y que raw.plot() pinte las crisis sombreadas.
    """
    return mne.Annotations(onset=crisis.inicio_s.values, duration=crisis.duracion_s.values,
                           description=crisis.tipo.values)


def tabla_vacia():
    """Tabla de crisis sin filas, con las mismas columnas (para ficheros sin crisis)."""
    return pd.DataFrame(columns=['inicio_s', 'fin_s', 'tipo', 'duracion_s'])
