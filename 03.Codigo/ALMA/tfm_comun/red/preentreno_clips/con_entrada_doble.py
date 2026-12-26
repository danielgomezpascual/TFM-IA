"""
Repetir el preentreno de F02.08 para 🏥 TUSZ con la ENTRADA DOBLE (EEG + EEG − lo normal del paciente) y guardarlo aparte.

Motivo para cambiar: que cambie cómo se preentrena la DCRNN con la entrada doble o dónde se guarda.

Por qué existe (plan "detectar crisis débiles y cortas", 2026-12-11): el detector de 🏥 TUSZ recibirá dos entradas
(F02.07): el EEG normalizado (40 números por canal y segundo) y su diferencia con lo normal de su paciente en los 10 min
anteriores (40 más, F02.05.TUSZ). Una red que espera 80 números no puede usar un codificador preentrenado con 40. Aquí
se repite el preentreno tal cual, cambiando solo la entrada:

    - Los mismos clips que F02.08 (muestra.elegir_clips con la misma semilla).
    - Normalización 'global' (la que mejor fue a la DCRNN en 🏥 TUSZ, F04.05.TUSZ), con la media y la desviación de los
      clips que APRENDEN. La diferencia con lo normal no se reescala: ya está centrada en 0 ("lo normal").
    - La red adivina el segundo siguiente de las 80 entradas (las dos partes cambian de un segundo al siguiente).
    - Sin copias debilitadas: el preentreno no usa etiquetas.
    - Se guarda en otro fichero: el codificador de F02.08 (el que usa 🧒 CHB-MIT) no se toca.
    - Si ya existe uno con la misma huella, se lee y no se repite.
"""

import time

import numpy as np
import pandas as pd

from tfm_comun.fondo_paciente.clips import cargar_fondo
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

ENTRADA_DOBLE = 'eeg_y_fondo'
NORMALIZACION_DOBLE = 'global'


def ruta_codificador_doble(carpeta):
    """Dónde se guarda: codificador_dcrnn_global_eeg_y_fondo.pt (lo leerá la Fase 4 de 🏥 TUSZ)."""
    return carpeta / f'codificador_dcrnn_{NORMALIZACION_DOBLE}_{ENTRADA_DOBLE}.pt'


def preentreno_entrada_doble(reparto, ruta_clips, ruta_fondo_clips, dispositivo, carpeta, base_huella,
                             reentrenar=False, progreso=None):
    """Preentrena (o lee) el codificador DCRNN con la entrada doble. Devuelve (guardado, historial, resumen, datos, valida).

    Parámetros:
        reparto: el de F02.06.TUSZ. ruta_fondo_clips: fondo_clips/ de F02.05.TUSZ. carpeta: dónde se guarda.
        base_huella: lo que define los datos (fechas de F02.05, F02.05.TUSZ y F02.06.TUSZ).
    guardado: lo mismo que leer_codificador(). resumen: clips, pacientes y errores. datos y valida: para comprobar.
    """
    ruta = ruta_codificador_doble(carpeta)
    ruta_historial = carpeta / f'historial_preentreno_{NORMALIZACION_DOBLE}_{ENTRADA_DOBLE}.csv'
    # 1) Los mismos clips que F02.08
    muestra = elegir_clips(reparto, n_clips=N_CLIPS, semilla=SEMILLA_PREENTRENO)
    codigo = huella({**base_huella, 'corpus': CORPUS_PREENTRENO, 'particion': PARTICION, 'n_clips': N_CLIPS,
                     'normalizacion': NORMALIZACION_DOBLE, 'entrada': ENTRADA_DOBLE, 'arquitectura': ARQUITECTURA,
                     'entrenamiento': ENTRENO_PREENTRENO, 'semilla': SEMILLA_PREENTRENO, 'clips': sorted(muestra.id_clip)})
    resumen = {'clips': len(muestra), 'pacientes': int(muestra.patient.nunique())}
    # 2) Los clips, su fondo y la caja con la entrada doble (también si ya está hecho: sirve para comprobar)
    lfft = cargar_lfft(muestra, ruta_clips, progreso=progreso)
    fondo = cargar_fondo(muestra, ruta_fondo_clips, progreso=progreso)
    aprende = np.flatnonzero(muestra.papel_preentreno.eq('aprende').to_numpy())
    valida = np.flatnonzero(muestra.papel_preentreno.eq('valida').to_numpy())
    datos = ClipsEnMemoria(lfft, muestra, 'ictal', NORMALIZACION_DOBLE, dispositivo,
                           globales=estadisticos_globales(lfft[aprende]), fondo=fondo, entrada=ENTRADA_DOBLE)
    n_entrada = datos.frecuencias_entrada
    # 3) ¿Ya está hecho con la misma huella?
    if ruta.exists() and ruta_historial.exists() and not reentrenar:
        guardado = leer_codificador(ruta)
        if guardado['origen'].get('huella') == codigo:
            return guardado, pd.read_csv(ruta_historial), {**resumen, **guardado['origen']['errores'], 'leido': True}, datos, valida
    # 4) Preentrenar igual que F02.08, con 80 entradas
    inicio = time.perf_counter()
    fijar_semillas(SEMILLA_PREENTRENO)
    red = crear_red(16, n_entrada, ARQUITECTURA).to(dispositivo)
    modelo = Preentreno(red.codificador, CabezaSiguiente(ARQUITECTURA['memoria'], n_entrada)).to(dispositivo)
    modelo, historial = preentrenar(modelo, datos, aprende, valida, semilla=SEMILLA_PREENTRENO, progreso=progreso)
    error_red, error_copiar = error_medio(modelo, datos, valida)
    errores = {'error_red_valida': float(error_red), 'error_copiar_valida': float(error_copiar),
               'mejora_sobre_copiar': float(1 - error_red / error_copiar),
               'mejor_epoca': int(historial.loc[historial.error_valida.idxmin(), 'epoca']),
               'minutos': (time.perf_counter() - inicio) / 60}
    # 5) Guardar aparte
    carpeta.mkdir(parents=True, exist_ok=True)
    guardar_codificador(modelo.codificador, ARQUITECTURA,
                        {'huella': codigo, 'normalizacion': NORMALIZACION_DOBLE, 'entrada': ENTRADA_DOBLE,
                         'n_frecuencias': n_entrada, 'corpus': CORPUS_PREENTRENO, 'particion': PARTICION,
                         'n_clips': len(muestra), 'fecha': time.strftime('%Y-%m-%d %H:%M'),
                         'mejor_epoca': errores['mejor_epoca'], 'errores': errores}, ruta=ruta)
    historial.to_csv(ruta_historial, index=False)
    return leer_codificador(ruta), historial, {**resumen, **errores, 'leido': False}, datos, valida
