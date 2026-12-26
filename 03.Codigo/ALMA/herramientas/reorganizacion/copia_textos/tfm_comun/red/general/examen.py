"""
Un examen entero con la red general de 🏥 TUSZ: elegir filas, entrenar (o leer) una red por semilla y poner nota.

Motivo para cambiar: que cambie el orden de los pasos de un examen con la red.

    1. deteccion/conjuntos.py: las filas que entrenan y las que se examinan (las mismas que XGBoost en F03.02.TUSZ).
    2. validacion.py: unos pacientes del entrenamiento validan (para parar a tiempo).
    3. Por cada semilla: si ya hay una red guardada con la misma huella, se lee; si no, se entrena y se guarda.
       La red de partida es nueva (crear_red) o la que dé crear_partida(semilla), p. ej. la DCRNN con el codificador
       preentrenado de F03.06 (preentreno_clips/almacen.crear_partida_dcrnn).
    4. puntuar.py: la nota media de las semillas para cada clip del examen.
redes_de_examen() lee las redes ya entrenadas de un examen (sin entrenar) para poner nota a otros clips (F03.06.TUSZ).
Las notas salen con las mismas columnas que las de XGBoost (deteccion/modelo_general.tabla_notas).
"""

import time

import numpy as np
import pandas as pd

from tfm_comun.deteccion.conjuntos import conjunto, pacientes_compartidos
from tfm_comun.deteccion.modelo_general import tabla_notas
from tfm_comun.red.clips.carga import cargar_lfft
from tfm_comun.red.clips.en_memoria import ClipsEnMemoria
from tfm_comun.red.clips.normalizar import estadisticos_globales
from tfm_comun.red.general.entrenar import entrenar_red_general
from tfm_comun.red.general.puntuar import notas_por_partes
from tfm_comun.red.general.parametros import FRACCION_VALIDACION
from tfm_comun.red.general.medias_paciente import completar_medias
from tfm_comun.red.general.validacion import apartar_validacion
from tfm_comun.red.modelo import crear_red
from tfm_comun.red.por_nino.almacen_redes import guardar_red, huella, leer_guardada, red_desde_guardada
from tfm_comun.red.reproducibilidad import fijar_semillas


def huella_examen(entreno, examen, base_huella, arquitectura, normalizacion, ajustes, fraccion_validacion,
                  con_medias=False, con_partida=False, etiqueta_partida=None):
    """La huella de las redes de un examen: si coincide con la guardada, la red se reutiliza.

    'partida' y 'medias' solo se añaden si se usan: así las redes ya guardadas de F03.03-F03.04.TUSZ siguen valiendo.
    """
    extra = {}
    if con_partida:
        extra['partida'] = etiqueta_partida
    if con_medias and normalizacion == 'paciente':
        extra['medias'] = 'naturales'
    return huella({**base_huella, 'fraccion_validacion': fraccion_validacion, 'examen': examen,
                   'arquitectura': arquitectura, 'normalizacion': normalizacion, 'ajustes': ajustes,
                   'pacientes': sorted(entreno.patient.unique()), **extra})


def redes_de_examen(reparto, examen, ruta_clips, dispositivo, carpeta_redes, base_huella, arquitectura, normalizacion,
                    semillas, ajustes=None, fraccion_validacion=FRACCION_VALIDACION, con_medias=False,
                    con_partida=False, etiqueta_partida=None):
    """Las redes YA ENTRENADAS de un examen (una por semilla) y, con normalizacion='global', su (media, desviacion).

    Sirve para poner nota a otros clips con las mismas redes (p. ej. el examen en continuo, F03.06.TUSZ) sin volver
    a entrenar. Los parámetros son los mismos con los que se llamó a examen_red(); si alguna red no está guardada con
    esa huella, para con un error que lo dice (hay que ejecutar antes el notebook que la entrena).
    """
    entreno, _ = conjunto(reparto, examen)
    entreno = entreno.reset_index(drop=True)
    codigo = huella_examen(entreno, examen, base_huella, arquitectura, normalizacion, ajustes, fraccion_validacion,
                           con_medias, con_partida, etiqueta_partida)
    redes = []
    for semilla in semillas:
        guardado = leer_guardada(carpeta_redes, examen, semilla, codigo)
        assert guardado is not None, (f'No hay red guardada para {examen}, semilla {semilla}, con esta configuración en '
                                      f'{carpeta_redes}. Ejecuta antes el notebook que la entrena.')
        red, _ = red_desde_guardada(guardado, dispositivo)
        redes.append(red.eval())
    globales = estadisticos_globales(cargar_lfft(entreno, ruta_clips)) if normalizacion == 'global' else None
    return redes, globales


def examen_red(reparto, examen, ruta_clips, dispositivo, carpeta_redes, base_huella, arquitectura, normalizacion,
               semillas, ajustes=None, reentrenar=False, progreso=None, fraccion_validacion=FRACCION_VALIDACION,
               medias=None, crear_partida=None, etiqueta_partida=None):
    """Un examen con la red. Devuelve (notas, historiales, info).

    Parámetros:
        examen: 'dev', 'eval' o 'pliegue_<k>'. base_huella: lo que define los datos (fechas de F02.05/F02.06, etc.).
        arquitectura, normalizacion, ajustes: los de la red (red/general/parametros.py).
        reentrenar: True = entrenar aunque haya redes guardadas con la misma huella.
        fraccion_validacion: parte de los pacientes del entrenamiento que valida (para parar a tiempo).
        medias: con normalizacion='paciente', las (nombres, medias) de medias_paciente.medias_naturales(): la media de
            cada paciente con todos sus clips del examen natural. Sin ellas, sale de los clips de entrenamiento
            (equilibrados: llevan media crisis dentro).
        crear_partida: función semilla -> red nueva en `dispositivo` (None = crear_red(arquitectura)).
        etiqueta_partida: lo que identifica esa partida en la huella (p. ej. la huella del preentreno).
    Con normalizacion='global', la media y la desviación salen de los clips de ENTRENAMIENTO y se usan también al
    poner nota al examen.
    """
    inicio = time.perf_counter()
    # 1) Las filas
    entreno, examinar = conjunto(reparto, examen)
    entreno = entreno.reset_index(drop=True)
    # 2) Validación: pacientes apartados (los mismos para todas las semillas)
    aprende, valida = apartar_validacion(entreno, fraccion_validacion)
    codigo = huella_examen(entreno, examen, base_huella, arquitectura, normalizacion, ajustes, fraccion_validacion,
                           con_medias=medias is not None, con_partida=crear_partida is not None,
                           etiqueta_partida=etiqueta_partida)
    # 3) Una red por semilla (leída o entrenada)
    datos, redes, historiales, leidas, globales, medias_anadidas = None, [], [], 0, None, 0
    if normalizacion == 'global':
        lfft_entreno = cargar_lfft(entreno, ruta_clips)
        globales = estadisticos_globales(lfft_entreno)
    for semilla in semillas:
        guardado = None if reentrenar else leer_guardada(carpeta_redes, examen, semilla, codigo)
        if guardado is not None:
            red, historial = red_desde_guardada(guardado, dispositivo)
            leidas += 1
        else:
            if datos is None:
                lfft = lfft_entreno if globales is not None else cargar_lfft(entreno, ruta_clips)
                medias_entreno = None
                if normalizacion == 'paciente' and medias is not None:
                    medias_entreno, medias_anadidas = completar_medias(medias, lfft, entreno)
                datos = ClipsEnMemoria(lfft, entreno, 'ictal', normalizacion, dispositivo, globales=globales,
                                       medias=medias_entreno)
            if crear_partida is None:
                fijar_semillas(semilla)
                red = crear_red(16, 40, arquitectura).to(dispositivo)
            else:
                red = crear_partida(semilla)
            red, historial = entrenar_red_general(red, datos, np.flatnonzero(aprende), np.flatnonzero(valida),
                                                  ajustes, semilla, progreso)
            guardar_red(carpeta_redes, red, examen, semilla, sorted(entreno.patient.unique()), codigo, arquitectura,
                        historial)
        redes.append(red)
        historiales.append(historial.assign(examen=examen, semilla=semilla))
    datos = lfft_entreno = None
    # 4) Notas del examen (media de las semillas)
    nota = notas_por_partes(redes, examinar, ruta_clips, normalizacion, dispositivo, progreso=progreso,
                            globales=globales)
    info = {'examen': examen, 'splits_entreno': sorted(entreno.split.unique()),
            'pacientes_entreno': int(entreno.patient.nunique()),
            'pacientes_valida': int(entreno.loc[valida, 'patient'].nunique()), 'clips_entreno': len(entreno),
            'recortados': int((entreno.segundos < entreno.segundos_validos - 1e-6).sum()),
            'pacientes_examen': int(examinar.patient.nunique()), 'clips_examen': len(examinar),
            'pacientes_compartidos': len(pacientes_compartidos(entreno, examinar)),
            'redes_leidas': leidas, 'redes_entrenadas': len(semillas) - leidas, 'medias_anadidas': medias_anadidas,
            'minutos': (time.perf_counter() - inicio) / 60}
    return tabla_notas(examinar, nota, examen), pd.concat(historiales, ignore_index=True), info
