"""
Catálogo de pacientes y ficheros de 🧒 CHB-MIT, para elegir qué mirar (lo usa el visor de EEG).

Motivo para cambiar: que cambie de dónde sale la lista de pacientes y ficheros.
Es la pareja de dataset/tusz/catalogo.py. No lee ningún EDF: sale del inventario de F01.01.CHB
(outputs/fase_01_exploracion/chbmit/01_inventario/edfs_chbmit.csv), con una fila por EDF.
"""

import pandas as pd

from tfm_comun.entorno.rutas import RUTA_OUTPUTS_FASE_01_CHBMIT

RUTA_INVENTARIO_EDFS = RUTA_OUTPUTS_FASE_01_CHBMIT / '01_inventario' / 'edfs_chbmit.csv'


def leer_inventario():
    """Lee el inventario de EDF de F01.01.CHB (una fila por fichero).

    Columnas que se usan: patient, file, duracion_s, fs, montaje y n_crisis.
    Si no existe, para con un error que dice qué notebook hay que ejecutar antes.
    """
    assert RUTA_INVENTARIO_EDFS.exists(), (f'No está {RUTA_INVENTARIO_EDFS}. Ejecuta antes F01.01.CHB '
                                           '(fase_01_exploracion/chbmit/01_inventario_chbmit.ipynb).')
    return pd.read_csv(RUTA_INVENTARIO_EDFS)


def resumen_pacientes(inventario):
    """Una fila por paciente: n_ficheros, horas y n_crisis, en orden (chb01, chb02...)."""
    return inventario.groupby('patient').agg(n_ficheros=('file', 'size'),
                                             horas=('duracion_s', lambda s: s.sum() / 3600),
                                             n_crisis=('n_crisis', 'sum')).sort_index()


def ficheros_paciente(inventario, paciente):
    """Los EDF de un paciente, en orden, con su duración y sus crisis."""
    return inventario[inventario.patient == paciente].sort_values('file').reset_index(drop=True)
