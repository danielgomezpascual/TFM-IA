"""
Poner nota a muchos clips (cientos de miles) leyéndolos por partes, con la media de varias redes (semillas).

Motivo para cambiar: que cambie cómo se reparten los clips del examen o cómo se juntan las semillas.

En sencillo: 🟡 dev son ~100.000 clips (1,6 GB). No hace falta tenerlos todos en memoria: se leen 20.000, cada red
(semilla) les pone nota, se apuntan y se pasa a los siguientes. La nota final de cada clip es la media de las redes.
Los clips se leen UNA vez para todas las semillas.
"""

import numpy as np

from tfm_comun.red.clips.carga import cargar_lfft
from tfm_comun.red.clips.en_memoria import ClipsEnMemoria
from tfm_comun.red.general.parametros import LOTE_PUNTUAR, PARTE_EXAMEN
from tfm_comun.red.por_nino.entrenar import puntuar


def notas_por_partes(redes, filas, ruta_clips, normalizacion, dispositivo, clase_positiva='ictal',
                     parte=PARTE_EXAMEN, progreso=None, globales=None):
    """Nota media (0-1) de las redes para cada fila, en el orden de `filas`.

    Parámetros:
        redes: lista de redes (una por semilla), en modo evaluación y en `dispositivo`.
        filas: filas del examen (filas_examinar(): con 'segundos' = segundos_validos, sin recortar).
        normalizacion: la de la red. Con 'paciente', las medias de cada paciente salen de sus propios clips de
            cada parte (sin mirar la clase); por eso se cortan las partes sin partir pacientes.
        globales: con 'global', la (media, desviacion) de los clips de ENTRENAMIENTO (nunca del examen).
    """
    filas = filas.reset_index(drop=True)
    salida = np.empty(len(filas), dtype=np.float32)
    # Partes de ~`parte` filas sin partir ningún paciente (las medias de 'paciente' necesitan todo el paciente)
    tamano = filas.groupby('patient', sort=False).size()
    corte, acumulado, partes = [], 0, []
    for paciente, n in tamano.items():
        corte.append(paciente)
        acumulado += n
        if acumulado >= parte:
            partes.append(corte)
            corte, acumulado = [], 0
    if corte:
        partes.append(corte)
    for pacientes in (partes if progreso is None else progreso(partes, leave=False)):
        posiciones = np.flatnonzero(filas.patient.isin(pacientes).to_numpy())
        trozo = filas.iloc[posiciones]
        datos = ClipsEnMemoria(cargar_lfft(trozo, ruta_clips), trozo, clase_positiva, normalizacion, dispositivo,
                               en_dispositivo=False, globales=globales)
        todas = np.arange(len(trozo))
        salida[posiciones] = np.mean([puntuar(red, datos, todas, LOTE_PUNTUAR) for red in redes], axis=0)
    return salida
