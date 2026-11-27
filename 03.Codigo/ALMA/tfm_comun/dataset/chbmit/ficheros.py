"""
Dónde está cada EDF de 🧒 CHB-MIT.

Motivo para cambiar: que cambie la estructura de carpetas de CHB-MIT.
Estructura: <paciente>/<fichero>.edf, p. ej. chb01/chb01_03.edf (el inicio de la carpeta es RUTA_CHBMIT, en rutas.py).
El paciente son siempre las 5 primeras letras del nombre del fichero ('chb17a_03' -> 'chb17').
"""

from tfm_comun.entorno.rutas import RUTA_CHBMIT


def paciente_de(fichero):
    """Paciente de un fichero: 'chb01_03' -> 'chb01' · 'chb17a_03' -> 'chb17'."""
    return fichero[:5]


def buscar_edf(fichero):
    """Ruta de UN EDF de CHB-MIT a partir de su nombre ('chb01_03'). Para con un error si no existe."""
    ruta = RUTA_CHBMIT / paciente_de(fichero) / f'{fichero}.edf'
    assert ruta.exists(), f'No encuentro {ruta}.'
    return ruta


def indice_edf():
    """Diccionario {nombre del fichero: ruta del EDF} de TODO CHB-MIT (686 ficheros).

    Ejemplo: edf_de = indice_edf();  ruta = edf_de['chb01_03']
    """
    return {ruta.stem: ruta for ruta in sorted(RUTA_CHBMIT.glob('chb*/*.edf'))}


def pacientes():
    """Lista de pacientes (carpetas chbXX) en orden: ['chb01', ..., 'chb24']."""
    return sorted(c.name for c in RUTA_CHBMIT.glob('chb*') if c.is_dir())
