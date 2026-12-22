"""
Dónde está cada EDF de 🏥 TUSZ.

Motivo para cambiar: que cambie la estructura de carpetas de TUSZ.
Estructura: edf/<split>/<paciente>/<sesión>/<montaje>/<fichero>.edf (el inicio de la carpeta es RUTA_EDF, en rutas.py).
"""

from tfm_comun.entorno.rutas import RUTA_EDF


def buscar_edf(fichero):
    """Encuentra la ruta de UN EDF de TUSZ a partir de su nombre ('aaaaacrb_s001_t001').

    Qué hace:
        El nombre empieza por el paciente ('aaaaacrb'), así que solo busca dentro de su carpeta, en todas
        las particiones y sesiones: edf/<split>/<paciente>/<sesión>/<montaje>/<fichero>.edf.
        Si no hay exactamente uno, para con un error que dice cuántos ha encontrado.

    Para localizar miles de ficheros es mejor indice_edf(), que recorre el corpus una sola vez.
    """
    paciente = fichero.split('_')[0]
    encontrados = list(RUTA_EDF.glob(f'*/{paciente}/*/*/{fichero}.edf'))
    assert len(encontrados) == 1, f'Se esperaba 1 EDF llamado {fichero}, hay {len(encontrados)}.'
    return encontrados[0]


def indice_edf():
    """Diccionario {nombre del fichero: ruta del EDF} de TODO TUSZ.

    Recorre las carpetas una sola vez (unos segundos) y después cada búsqueda es instantánea.
    Mucho más rápido que llamar miles de veces a buscar_edf(). Lo usa F02.02.TUSZ (fase_02_preparacion/tusz/02_preprocesado).
    Ejemplo: edf_de = indice_edf();  ruta = edf_de['aaaaacrb_s001_t001']
    """
    return {ruta.stem: ruta for ruta in RUTA_EDF.glob('*/*/*/*/*.edf')}
