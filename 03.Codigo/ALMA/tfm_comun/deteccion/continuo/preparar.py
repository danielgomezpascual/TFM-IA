"""
Preparar el examen en continuo: cada EDF ENTERO pasa por la misma cadena que los tramos de la Fase 2.

Motivo para cambiar: que cambie cómo se convierte un fichero entero en clips (la cadena es la de F02.02 y F02.05).

    EDF ──► F02.02 (montaje TCP, µV, 256 Hz, 0,5-40 Hz + notch)  ──► 16 canales comunes ──► clips de 12 s seguidos,
            desde el principio del fichero (sin los 10 primeros s) ──► log-FFT de cada segundo (F02.05) ──► .npy

Son exactamente las funciones de la Fase 2 (senal/preprocesado.py, adaptador/): los modelos ven lo mismo que vieron al
aprender. Lo único distinto es QUÉ se corta: antes, tramos elegidos (⚡ y 💤 lejos de las crisis); ahora, todo.

Cada fichero se guarda en clips/<split>/<fichero>.npy (todos sus clips) y su tabla en clips/<split>/<fichero>.csv.
Si se corta la ejecución, al volver a lanzar se salta lo que ya está hecho.
"""

import time

import numpy as np
import pandas as pd

from tfm_comun.adaptador.canales import elegir_canales, indices_canales
from tfm_comun.adaptador.cortes import cortar, cortes_tramo
from tfm_comun.adaptador.disco import guardar_clips
from tfm_comun.adaptador.log_fft import log_fft_clips, picos_uv
from tfm_comun.dataset.tipos_crisis import grupo
from tfm_comun.dataset.tusz.anotaciones import crisis_del_fichero
from tfm_comun.dataset.tusz.edf import leer_edf
from tfm_comun.deteccion.continuo.parametros import CLIP_S, CORPUS, DESCARTE_INICIO_S, MIN_SEGUNDOS
from tfm_comun.senal.preprocesado import preprocesar_raw
from tfm_comun.senal.remuestreo import FS_OBJETIVO

COLUMNAS_CLIPS = ['split', 'patient', 'session', 'file', 'id_clip', 'ruta_clips', 'fila', 'clip_desde_s',
                  'segundos_validos', 'segundos_crisis', 'clase', 'crisis_id', 'tipo', 'grupo', 'pico_uv',
                  'canales_validos']
COLUMNAS_CRISIS = ['split', 'patient', 'file', 'crisis_id', 'inicio_s', 'fin_s', 'duracion_s', 'tipo', 'grupo']


def ficheros_particion(inventario, edf_de, split):
    """Los EDF de una partición (TODOS: también los de pacientes sin crisis), con su ruta.

    Parámetros:
        inventario: dataset/tusz/catalogo.leer_inventario(). edf_de: dataset/tusz/ficheros.indice_edf().
    Devuelve: DataFrame (split, patient, session, file, edf_dur_s, n_seiz_events_bi, ruta_edf), ordenado.
    """
    d = inventario[inventario.split == split].sort_values('file').copy()
    d['ruta_edf'] = d.file.map(edf_de)
    assert d.ruta_edf.notna().all(), f'No encuentro el EDF de: {d.loc[d.ruta_edf.isna(), "file"].tolist()[:5]}'
    return d[['split', 'patient', 'session', 'file', 'edf_dur_s', 'n_seiz_events_bi', 'ruta_edf']].reset_index(drop=True)


def crisis_con_id(ruta_edf, fichero, split, paciente):
    """Las crisis del fichero (del .csv_bi y del .csv) con el mismo nombre que en la Fase 2: <fichero>_c00, _c01..."""
    c = crisis_del_fichero(ruta_edf).sort_values('inicio_s').reset_index(drop=True)
    c['crisis_id'] = [f'{fichero}_c{k:02d}' for k in range(len(c))]
    c['grupo'] = [grupo(t) for t in c.tipo]
    return c.assign(split=split, patient=paciente, file=fichero)[COLUMNAS_CRISIS]


def etiquetar(clips, crisis):
    """Para cada clip: cuántos segundos de crisis tiene dentro y de qué crisis (la que más ocupa).

    Un clip es ⚡ ictal si tiene ALGO de crisis dentro (any-overlap); si no, 💤 interictal. Así ningún segundo de
    crisis se queda sin clip que lo represente.
    """
    desde = clips.clip_desde_s.to_numpy()
    hasta = desde + clips.segundos_validos.to_numpy()
    segundos = np.zeros(len(clips))
    crisis_id = np.full(len(clips), None, dtype=object)
    tipo = np.full(len(clips), 'bckg', dtype=object)
    for _, c in crisis.iterrows():
        solape = np.clip(np.minimum(hasta, c.fin_s) - np.maximum(desde, c.inicio_s), 0, None)
        mejor = solape > segundos
        segundos = np.where(mejor, solape, segundos)
        crisis_id[mejor], tipo[mejor] = c.crisis_id, c.tipo
    return clips.assign(segundos_crisis=segundos, clase=np.where(segundos > 0, 'ictal', 'interictal'),
                        crisis_id=crisis_id, tipo=tipo, grupo=[grupo(t) if t != 'bckg' else 'bckg' for t in tipo])


def preparar_fichero(fichero, carpeta_clips):
    """Un EDF entero -> sus clips en disco y su tabla. fichero: una fila de ficheros_particion().

    Devuelve: (clips, crisis): DataFrames con COLUMNAS_CLIPS y COLUMNAS_CRISIS.
    """
    # 1) Leer y preprocesar el EDF ENTERO, como F02.02 (montaje TCP, µV, 256 Hz, filtro causal)
    raw = leer_edf(fichero.ruta_edf)
    senal, validos = preprocesar_raw(raw)
    duracion = senal.shape[1] / FS_OBJETIVO
    # 2) Los 16 canales comunes y los clips de 12 s seguidos desde el principio (sin el arranque del filtro), como F02.05
    comunes = elegir_canales(senal, CORPUS)
    cortes = cortes_tramo([(0.0, duracion)], duracion, 0.0, CLIP_S, DESCARTE_INICIO_S, MIN_SEGUNDOS)
    trozos = cortar(comunes, FS_OBJETIVO, cortes, CLIP_S)
    lfft = log_fft_clips(trozos, FS_OBJETIVO, cortes.segundos_validos)
    # 3) Guardar los clips (un .npy por fichero, como F02.05: un .npy por tramo)
    relativa = f'{fichero.split}/{fichero.file}.npy'
    guardar_clips(carpeta_clips / relativa, lfft)
    # 4) La tabla de clips con su etiqueta (de las anotaciones del propio EDF)
    crisis = crisis_con_id(fichero.ruta_edf, fichero.file, fichero.split, fichero.patient)
    clips = pd.DataFrame({
        'split': fichero.split, 'patient': fichero.patient, 'session': fichero.session, 'file': fichero.file,
        'id_clip': [f'{fichero.file}_continuo_{round(d * 1000):09d}' for d in cortes.desde_s],
        'ruta_clips': relativa, 'fila': np.arange(len(cortes)), 'clip_desde_s': cortes.desde_s.to_numpy(),
        'segundos_validos': cortes.segundos_validos.to_numpy(), 'pico_uv': picos_uv(trozos, FS_OBJETIVO, cortes.segundos_validos),
        'canales_validos': int(np.asarray(validos)[indices_canales(CORPUS)].sum()),   # de los 16 comunes
    })
    clips = etiquetar(clips, crisis)
    return clips[COLUMNAS_CLIPS], crisis


def preparar_particion(ficheros, carpeta_clips, progreso=None):
    """Todos los ficheros de una partición. Se salta los que ya están hechos (su .npy y su .csv existen).

    Devuelve: (clips, crisis, errores, segundos): las tablas de todos los ficheros, los que fallaron y lo que tardó.
    """
    inicio = time.perf_counter()
    partes_clips, partes_crisis, errores = [], [], []
    filas = list(ficheros.itertuples(index=False))
    for f in (filas if progreso is None else progreso(filas)):
        ruta_npy = carpeta_clips / f.split / f'{f.file}.npy'
        ruta_csv, ruta_crisis = ruta_npy.with_suffix('.csv'), ruta_npy.with_name(f'{f.file}_crisis.csv')
        if ruta_npy.exists() and ruta_csv.exists() and ruta_crisis.exists():
            partes_clips.append(pd.read_csv(ruta_csv))
            partes_crisis.append(pd.read_csv(ruta_crisis))
            continue
        try:
            clips, crisis = preparar_fichero(f, carpeta_clips)
        except Exception as error:                      # un EDF roto no para todo: se apunta y se sigue
            errores.append({'file': f.file, 'error': f'{type(error).__name__}: {error}'})
            continue
        clips.to_csv(ruta_csv, index=False)
        crisis.to_csv(ruta_crisis, index=False)
        partes_clips.append(clips)
        partes_crisis.append(crisis)
    clips = pd.concat(partes_clips, ignore_index=True) if partes_clips else pd.DataFrame(columns=COLUMNAS_CLIPS)
    crisis = pd.concat(partes_crisis, ignore_index=True) if partes_crisis else pd.DataFrame(columns=COLUMNAS_CRISIS)
    return clips, crisis, pd.DataFrame(errores, columns=['file', 'error']), time.perf_counter() - inicio
