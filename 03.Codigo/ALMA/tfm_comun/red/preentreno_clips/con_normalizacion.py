"""
Repetir el preentreno de F03.06 con OTRA normalización (F03.05.TUSZ: la global) y guardarlo aparte.

Motivo para cambiar: que cambie cómo se repite el preentreno con otra normalización o dónde se guarda.

Por qué existe: el preentreno de F03.06 se hizo con normalización POR PACIENTE (la que usa 🧒 CHB-MIT). En 🏥 TUSZ,
la prueba rápida de F03.05.TUSZ mostró que esa normalización hunde a la DCRNN y que la global va mucho mejor. Para
probar el preentreno en igualdad de condiciones, aquí se repite TAL CUAL (los mismos clips, la misma red, el mismo
entrenamiento, la misma semilla) cambiando solo la normalización.

    - Los mismos clips que F03.06 (muestra.elegir_clips con la misma semilla): mismos pacientes vistos, misma fuga.
    - Normalización 'global': la media y la desviación salen de los clips que APRENDEN (no de los de validación).
    - Se guarda en otro fichero: el codificador de F03.06 (el que usa F03.07.CHB) no se toca.
    - Si ya existe uno con la misma huella, se lee y no se repite.
"""

import time

import numpy as np
import pandas as pd

from tfm_comun.red.clips.carga import cargar_lfft
from tfm_comun.red.clips.en_memoria import ClipsEnMemoria
from tfm_comun.red.clips.normalizar import estadisticos_globales
from tfm_comun.red.modelo import crear_red
from tfm_comun.red.por_nino.almacen_redes import huella
from tfm_comun.red.preentreno_clips.almacen import guardar_codificador, leer_codificador
from tfm_comun.red.preentreno_clips.entrenar import Preentreno, error_medio, preentrenar
from tfm_comun.red.preentreno_clips.muestra import elegir_clips
from tfm_comun.red.preentreno_clips.parametros import (ARQUITECTURA, CORPUS_PREENTRENO, ENTRENO_PREENTRENO, N_CLIPS,
                                                       PARTICION, SEMILLA_PREENTRENO)
from tfm_comun.red.redes.dcrnn_clip import CabezaSiguiente
from tfm_comun.red.reproducibilidad import fijar_semillas


def preentreno_con_normalizacion(reparto, ruta_clips, dispositivo, carpeta, normalizacion, base_huella,
                                 reentrenar=False, progreso=None):
    """Preentrena (o lee) el codificador DCRNN con otra normalización. Devuelve (guardado, historial, resumen).

    Parámetros:
        reparto: el de F02.06.TUSZ (sin filtrar por examen). carpeta: dónde se guarda (codificador_dcrnn_<norm>.pt,
            historial_preentreno_<norm>.csv). normalizacion: 'global' (la que se prueba en F03.05.TUSZ).
        base_huella: lo que define los datos (fechas de F02.05/F02.06).
    guardado: lo mismo que leer_codificador() (estado, arquitectura, origen). resumen: clips, pacientes, errores.
    """
    assert normalizacion == 'global', "Solo está pensado para la 'global' (la 'paciente' ya es la de F03.06)."
    ruta = carpeta / f'codificador_dcrnn_{normalizacion}.pt'
    ruta_historial = carpeta / f'historial_preentreno_{normalizacion}.csv'
    # 1) Los mismos clips que F03.06
    muestra = elegir_clips(reparto, n_clips=N_CLIPS, semilla=SEMILLA_PREENTRENO)
    codigo = huella({**base_huella, 'corpus': CORPUS_PREENTRENO, 'particion': PARTICION, 'n_clips': N_CLIPS,
                     'normalizacion': normalizacion, 'arquitectura': ARQUITECTURA, 'entrenamiento': ENTRENO_PREENTRENO,
                     'semilla': SEMILLA_PREENTRENO, 'clips': sorted(muestra.id_clip)})
    resumen = {'clips': len(muestra), 'pacientes': int(muestra.patient.nunique()), 'id_clips': set(muestra.id_clip)}
    # 2) ¿Ya está hecho con la misma huella?
    if ruta.exists() and ruta_historial.exists() and not reentrenar:
        guardado = leer_codificador(ruta)
        if guardado['origen'].get('huella') == codigo:
            historial = pd.read_csv(ruta_historial)
            return guardado, historial, {**resumen, **guardado['origen']['errores'], 'leido': True}
    # 3) Leer los clips y normalizar con la media y la desviación de los que aprenden
    lfft = cargar_lfft(muestra, ruta_clips, progreso=progreso)
    aprende = np.flatnonzero(muestra.papel_preentreno.eq('aprende').to_numpy())
    valida = np.flatnonzero(muestra.papel_preentreno.eq('valida').to_numpy())
    datos = ClipsEnMemoria(lfft, muestra, 'ictal', normalizacion, dispositivo,
                           globales=estadisticos_globales(lfft[aprende]))
    # 4) Preentrenar igual que F03.06
    inicio = time.perf_counter()
    fijar_semillas(SEMILLA_PREENTRENO)
    red = crear_red(16, 40, ARQUITECTURA).to(dispositivo)
    modelo = Preentreno(red.codificador, CabezaSiguiente(ARQUITECTURA['memoria'], 40)).to(dispositivo)
    modelo, historial = preentrenar(modelo, datos, aprende, valida, semilla=SEMILLA_PREENTRENO, progreso=progreso)
    error_red, error_copiar = error_medio(modelo, datos, valida)
    errores = {'error_red_valida': float(error_red), 'error_copiar_valida': float(error_copiar),
               'mejora_sobre_copiar': float(1 - error_red / error_copiar),
               'mejor_epoca': int(historial.loc[historial.error_valida.idxmin(), 'epoca']),
               'minutos': (time.perf_counter() - inicio) / 60}
    # 5) Guardar aparte
    carpeta.mkdir(parents=True, exist_ok=True)
    guardar_codificador(modelo.codificador, ARQUITECTURA,
                        {'huella': codigo, 'normalizacion': normalizacion, 'corpus': CORPUS_PREENTRENO,
                         'particion': PARTICION, 'n_clips': len(muestra), 'fecha': time.strftime('%Y-%m-%d %H:%M'),
                         'mejor_epoca': errores['mejor_epoca'], 'errores': errores}, ruta=ruta)
    historial.to_csv(ruta_historial, index=False)
    return leer_codificador(ruta), historial, {**resumen, **errores, 'leido': False}
