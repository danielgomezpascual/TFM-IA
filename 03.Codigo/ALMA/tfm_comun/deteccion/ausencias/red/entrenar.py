"""
Entrenar la red de la rama en un pliegue (una red por semilla), o leerla si ya está guardada con la misma huella.

Motivo para cambiar: que cambie cómo se entrena, se guarda o se reutiliza la red de un pliegue.

Usa las piezas del detector general, sin cambiarlas: ClipsEnMemoria (sirve los lotes, normaliza y refleja izquierda-
derecha), entrenar_red_general (parada temprana con la AUC pesada de los pacientes de validación) y el almacén de redes.
La única diferencia: la clase positiva es 'ausencia' (no 'ictal') y los clips tienen 4 pasos.
"""

import numpy as np

from tfm_comun.deteccion.ausencias import parametros as PA
from tfm_comun.red.clips.en_memoria import ClipsEnMemoria
from tfm_comun.red.clips.normalizar import estadisticos_globales
from tfm_comun.red.general.entrenar import entrenar_red_general
from tfm_comun.red.modelo import crear_red
from tfm_comun.red.por_nino.almacen_redes import guardar_red, huella, leer_guardada, red_desde_guardada
from tfm_comun.red.reproducibilidad import fijar_semillas

CLASE_POSITIVA = 'ausencia'


def filas_red(filas, pesos):
    """Las columnas que piden ClipsEnMemoria y la validación: 'peso' y 'segundos' (los clips son completos: 4 s)."""
    return filas.assign(peso=pesos, segundos=float(PA.CLIP_S))


def huella_pliegue(base, pliegue, pacientes, arquitectura, normalizacion, ajustes, validacion):
    """Lo que identifica a las redes de un pliegue: si cambia algo, se vuelven a entrenar."""
    return huella({**base, 'pliegue': int(pliegue), 'pacientes': sorted(pacientes), 'arquitectura': arquitectura,
                   'normalizacion': normalizacion, 'ajustes': ajustes, 'validacion': validacion})


def pliegue_red(clips, muestra, k, base_huella, validacion=None):
    """Todo lo que define el entrenamiento de la red del pliegue k (F03.17.TUSZ), igual cada vez que se pide.

    Parámetros:
        clips: los de F03.14.TUSZ ya preparados (continuo/rama_pliegues.preparar_clips). muestra: máscara de la muestra.
        validacion: (pacientes con ausencias, fracción de los demás); por defecto, la de parametros.py.
    Devuelve: (posiciones en clips, filas con peso y segundos, aprende, valida, codigo de la huella).
    """
    from tfm_comun.deteccion.ausencias.pesos import pesos
    from tfm_comun.deteccion.ausencias.red import parametros as PR
    from tfm_comun.deteccion.ausencias.red.validacion import apartar
    n_aus, fraccion = validacion or (PR.VALIDA_CON_AUSENCIAS, PR.FRACCION_VALIDA_OTROS)
    pos = np.flatnonzero(np.asarray(muestra) & clips.pliegue.ne(k).to_numpy())
    filas = clips.iloc[pos].reset_index(drop=True)
    filas = filas_red(filas, pesos(filas, PA.PESO_GRUPOS))
    aprende, valida = apartar(filas, n_aus, fraccion, semilla=k)
    codigo = huella_pliegue(base_huella, k, filas.patient.unique(), PR.ARQUITECTURA, PR.NORMALIZACION, PR.AJUSTES,
                            sorted(filas.loc[valida, 'patient'].unique()))
    return pos, filas, aprende, valida, codigo


def base_huella(resumen_14):
    """La parte común de la huella de las redes de la rama: de qué F03.14.TUSZ salen los clips y con qué muestra."""
    from tfm_comun.deteccion.ausencias.red import parametros as PR
    return {'fecha_f0314': resumen_14['fecha'], 'max_clips': PR.MAX_CLIPS_PACIENTE_GRUPO,
            'semilla_muestra': PR.SEMILLA_MUESTRA, 'pesos': PA.PESO_GRUPOS,
            'validacion': (PR.VALIDA_CON_AUSENCIAS, PR.FRACCION_VALIDA_OTROS)}


def redes_pliegue(lfft, filas, aprende, valida, carpeta, pliegue, semillas, codigo, arquitectura, normalizacion, ajustes,
                  dispositivo, reentrenar=False, progreso=None):
    """Las redes de un pliegue (una por semilla) y los estadísticos de su normalización.

    Parámetros:
        lfft: (filas, 4, 16, 40) de los clips que aprenden o validan. filas: con 'clase', 'peso', 'segundos', 'patient'.
        aprende, valida: máscaras sobre filas.
    Devuelve: (redes, globales, historiales, leidas).
    """
    globales = estadisticos_globales(lfft) if normalizacion == 'global' else None
    datos, redes, historiales, leidas = None, [], [], 0
    examen = f'pliegue_{int(pliegue)}'
    for semilla in semillas:
        guardado = None if reentrenar else leer_guardada(carpeta, examen, semilla, codigo)
        if guardado is not None:
            red, historial = red_desde_guardada(guardado, dispositivo)
            leidas += 1
        else:
            if datos is None:
                datos = ClipsEnMemoria(lfft, filas, CLASE_POSITIVA, normalizacion, dispositivo, globales=globales)
            fijar_semillas(semilla)
            red = crear_red(16, 40, arquitectura).to(dispositivo)
            red, historial = entrenar_red_general(red, datos, np.flatnonzero(aprende), np.flatnonzero(valida), ajustes,
                                                  semilla, progreso)
            guardar_red(carpeta, red, examen, semilla, sorted(filas.loc[aprende, 'patient'].unique()), codigo,
                        arquitectura, historial)
        redes.append(red.eval())
        historiales.append(historial.assign(pliegue=int(pliegue), semilla=semilla))
    return redes, globales, historiales, leidas
