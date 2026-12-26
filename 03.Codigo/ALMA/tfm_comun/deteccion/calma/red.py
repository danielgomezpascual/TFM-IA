"""La DCRNN aprende también de los pacientes sin crisis (F04.19.TUSZ).

Motivo para cambiar: que cambie cómo entra la calma en el entrenamiento de la red.

La receta es la de d4_doble (F04.05.TUSZ): misma red, mismos clips, pesos, ajustes y semillas. Solo se AÑADEN los mismos
clips de calma que ya usa XGBoost (F04.17.TUSZ), con el mismo peso. Dos cuidados:
    - Validan los MISMOS pacientes que antes. La calma solo aprende: si contara al repartir, se apartarían el triple de
      pacientes con crisis y la red aprendería de menos crisis.
    - La media y la desviación para normalizar son las de antes: así lo único que cambia es la calma.

    clips_y_fondo()        -> los clips de unos segundos de un EDF y lo normal del paciente en cada uno.
    guardar_clips_calma()  -> los clips de calma, paciente a paciente (se puede parar y seguir).
    entrenar_red()         -> las redes de un pliegue (o leerlas, si ya están).
    recorrer_notas()       -> la nota de todo el EEG con las redes nuevas (se puede parar y seguir).
"""

import json
import time

import numpy as np
import pandas as pd
import torch

from tfm_comun.deteccion.ausencias.senal import limpiar_edf
from tfm_comun.deteccion.conjuntos import conjunto
from tfm_comun.deteccion.continuo.recorrer import clips_de_segundos, cortes_salto, lfft_segundos_de, por_segundo
from tfm_comun.fondo_paciente import parametros as PF
from tfm_comun.fondo_paciente.calculo import fondo_causal
from tfm_comun.fondo_paciente.clips import cargar_fondo, fondo_de_clips
from tfm_comun.red.clips.carga import cargar_lfft
from tfm_comun.red.clips.en_memoria import ClipsEnMemoria
from tfm_comun.red.clips.normalizar import estadisticos_globales
from tfm_comun.red.general.entrenar import entrenar_red_general
from tfm_comun.red.general.parametros import ARQUITECTURA_DCRNN, LOTE_PUNTUAR, PELDANOS_DCRNN, SEMILLAS
from tfm_comun.red.general.validacion import apartar_validacion
from tfm_comun.red.modelo import crear_red
from tfm_comun.red.por_nino.almacen_redes import guardar_red, huella, leer_guardada, red_desde_guardada
from tfm_comun.red.por_nino.entrenar import puntuar
from tfm_comun.red.reproducibilidad import fijar_semillas
from tfm_comun.senal.remuestreo import FS_OBJETIVO

RECETA = PELDANOS_DCRNN['d4_doble']
N_FRECUENCIAS = 80                                   # entrada doble: el EEG y su diferencia con lo normal


def clips_y_fondo(senal, desde_s, segundos_validos, fondo_global):
    """(clips (n, 12, 16, 40), lo normal (n, 16, 40)) float16, con la MISMA cuenta que F04.06.TUSZ."""
    desde = np.asarray(desde_s, float)
    lfft_s, energia, _ = por_segundo(senal)
    fondos, _ = fondo_causal(lfft_segundos_de(lfft_s, energia), 60 * PF.MINUTOS_FONDO, PF.PASO_FONDO_S, PF.MIN_HISTORIA_S,
                             PF.DESCARTE_INICIO_S, PF.SUBMUESTREO_S)
    fondo, _ = fondo_de_clips(fondos, desde, PF.PASO_FONDO_S, fondo_global)
    return clips_de_segundos(lfft_s, energia, desde, np.asarray(segundos_validos, float)), fondo


def _preparar_carpeta(carpeta, huella_datos):
    """Crea la carpeta; si lo guardado es de otra configuración, se borra y se rehace."""
    carpeta.mkdir(parents=True, exist_ok=True)
    h, ruta = json.loads(json.dumps(huella_datos, default=str)), carpeta / 'huella.json'
    if not (ruta.exists() and json.loads(ruta.read_text(encoding='utf-8')) == h):
        for viejo in [*carpeta.glob('*.csv'), *carpeta.glob('*.npy')]:
            viejo.unlink()
        ruta.write_text(json.dumps(h, indent=4, ensure_ascii=False), encoding='utf-8')


def _por_pacientes(tabla, carpeta, hacer, progreso):
    """Llama a hacer(paciente, filas) con los que faltan. Uno que falla no para el resto: se apunta y se reintenta otra vez."""
    inicio, errores, grupos = time.perf_counter(), [], list(tabla.groupby('patient', sort=True))
    for paciente, g in (grupos if progreso is None else progreso(grupos, desc='pacientes', unit='paciente')):
        if not (carpeta / f'{paciente}.csv').exists():
            try:
                hacer(paciente, g)
            except Exception as error:
                errores.append({'patient': paciente, 'error': f'{type(error).__name__}: {error}'})
    return pd.DataFrame(errores, columns=['patient', 'error']), (time.perf_counter() - inicio) / 60


def guardar_clips_calma(calma, ruta_edf_de, fondo_global, carpeta, huella_datos, progreso=None):
    """Rehace los clips de calma de F04.17.TUSZ: <paciente>_clips.npy, <paciente>_fondo.npy y <paciente>.csv."""
    _preparar_carpeta(carpeta, huella_datos)

    def hacer(paciente, g):
        filas, clips, fondos = [], [], []
        for f, t in g.sort_values(['file', 'clip_desde_s']).groupby('file', sort=True):
            senal, _, _ = limpiar_edf(ruta_edf_de[f])
            x, fondo = clips_y_fondo(senal, t.clip_desde_s, t.segundos_validos, fondo_global)
            filas.append(t), clips.append(x), fondos.append(fondo)
        np.save(carpeta / f'{paciente}_clips.npy', np.concatenate(clips))
        np.save(carpeta / f'{paciente}_fondo.npy', np.concatenate(fondos))
        pd.concat(filas, ignore_index=True).to_csv(carpeta / f'{paciente}.csv', index=False)       # el último: lo marca como hecho

    return _por_pacientes(calma, carpeta, hacer, progreso)


def leer_clips_calma(carpeta, pacientes):
    """(filas, clips, lo normal) de la calma de esos pacientes, en el mismo orden."""
    pacientes = sorted(pacientes)
    return (pd.concat([pd.read_csv(carpeta / f'{p}.csv') for p in pacientes], ignore_index=True),
            np.concatenate([np.load(carpeta / f'{p}_clips.npy') for p in pacientes]),
            np.concatenate([np.load(carpeta / f'{p}_fondo.npy') for p in pacientes]))


def entrenar_red(reparto, k, calma, clips_calma, fondo_calma, fraccion, ruta_clips, ruta_fondo, dispositivo, carpeta_redes, base_huella,
                 semillas=SEMILLAS, ajustes=None):
    """Las redes del pliegue k con calma. calma: filas con 'patient', 'pliegue' y 'segundos_validos' (en el orden de sus clips).

    Devuelve: ({'redes', 'globales'}, historial, info). Si ya están guardadas con la misma configuración, se leen.
    """
    inicio = time.perf_counter()
    ajustes = ajustes if ajustes is not None else RECETA['ajustes']
    entreno, examinar = conjunto(reparto, f'pliegue_{k}')
    entreno = entreno.reset_index(drop=True)
    _, valida = apartar_validacion(entreno, RECETA['fraccion_validacion'])          # los mismos pacientes que en d4_doble
    usa = (calma.pliegue != k).to_numpy()
    c = calma[usa]
    peso_calma = (1 / c.groupby('patient').patient.transform('size').to_numpy(float)                  # cada paciente pesa lo mismo
                  * entreno.peso.sum() * fraccion / (1 - fraccion) / c.patient.nunique())
    filas = pd.concat([entreno[['patient', 'clase', 'peso', 'segundos']],
                       pd.DataFrame({'patient': c.patient.to_numpy(), 'clase': 'interictal', 'peso': peso_calma, 'segundos': c.segundos_validos.to_numpy()})],
                      ignore_index=True)
    codigo = huella({**base_huella, 'pliegue': k, 'arquitectura': ARQUITECTURA_DCRNN, 'ajustes': ajustes, 'fraccion': fraccion,
                     'pacientes': sorted(filas.patient.unique()), 'clips': len(filas)})
    clips = cargar_lfft(entreno, ruta_clips)
    globales, datos, redes, historiales, leidas = estadisticos_globales(clips), None, [], [], 0
    for s in semillas:
        guardada = leer_guardada(carpeta_redes, f'pliegue_{k}', s, codigo)
        if guardada is not None:
            red, historial = red_desde_guardada(guardada, dispositivo, n_frecuencias=N_FRECUENCIAS)
            leidas += 1
        else:
            if datos is None:
                datos = ClipsEnMemoria(np.concatenate([clips, clips_calma[usa]]), filas, 'ictal', 'global', dispositivo, globales=globales,
                                       fondo=np.concatenate([cargar_fondo(entreno, ruta_fondo), fondo_calma[usa]]), entrada='eeg_y_fondo')
            fijar_semillas(s)
            red = crear_red(16, N_FRECUENCIAS, ARQUITECTURA_DCRNN).to(dispositivo)
            valida_todas = np.r_[valida, np.zeros(len(c), bool)]                    # la calma solo aprende
            red, historial = entrenar_red_general(red, datos, np.flatnonzero(~valida_todas), np.flatnonzero(valida_todas), ajustes, s)
            guardar_red(carpeta_redes, red, f'pliegue_{k}', s, sorted(filas.patient.unique()), codigo, ARQUITECTURA_DCRNN, historial)
        redes.append(red.eval())
        historiales.append(historial.assign(pliegue=k, semilla=s))
    datos = None
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    info = {'pliegue': k, 'clips de antes': len(entreno), 'clips de calma': len(c), 'parte del peso': float(peso_calma.sum() / filas.peso.sum()),
            'pacientes que validan': int(entreno.patient[valida].nunique()),
            'comparte pacientes': len(set(filas.patient) & set(examinar.patient)) + int((c.pliegue == k).sum()),
            'redes leídas': leidas, 'minutos': (time.perf_counter() - inicio) / 60}
    return {'redes': redes, 'globales': globales}, pd.concat(historiales, ignore_index=True), info


def notas_senal(senal, r, fondo_global, dispositivo):
    """La nota (media de las semillas) de cada clip de un fichero entero: clip_desde_s y nota."""
    cortes = cortes_salto(senal.shape[1] / FS_OBJETIVO)
    t = pd.DataFrame({'clip_desde_s': cortes.desde_s.to_numpy(), 'nota': np.zeros(len(cortes))})
    if len(cortes) == 0:
        return t
    clips, fondo = clips_y_fondo(senal, cortes.desde_s, cortes.segundos_validos, fondo_global)
    filas = pd.DataFrame({'patient': 'x', 'clase': 'interictal', 'peso': 1.0, 'segundos': cortes.segundos_validos.to_numpy()})
    datos = ClipsEnMemoria(clips, filas, 'ictal', 'global', dispositivo, en_dispositivo=False, globales=r['globales'], fondo=fondo, entrada='eeg_y_fondo')
    return t.assign(nota=np.round(np.mean([puntuar(red, datos, np.arange(len(filas)), LOTE_PUNTUAR) for red in r['redes']], axis=0), 5))


def recorrer_notas(ficheros, pliegue_de, redes, fondo_global, dispositivo, carpeta, huella_datos, progreso=None):
    """La nota de todo el EEG: <paciente>.csv con file, clip_desde_s y nota. redes: {pliegue: entrenar_red()[0]}."""
    _preparar_carpeta(carpeta, huella_datos)

    def hacer(paciente, g):
        partes = [notas_senal(limpiar_edf(f.ruta_edf)[0], redes[int(pliegue_de[paciente])], fondo_global, dispositivo).assign(file=f.file)
                  for f in g.sort_values('file').itertuples(index=False)]
        pd.concat(partes, ignore_index=True)[['file', 'clip_desde_s', 'nota']].to_csv(carpeta / f'{paciente}.csv', index=False)

    return _por_pacientes(ficheros, carpeta, hacer, progreso)
