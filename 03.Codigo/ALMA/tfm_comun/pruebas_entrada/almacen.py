"""
Calcular las medidas de las cuatro recetas para muchos clips, leyendo cada EDF una vez, y guardarlas por partes.

Motivo para cambiar: que cambie cómo se recorren los EDF o cómo se guardan las medidas.

En sencillo, para cada bloque de lectura (bloques.py):
    leer el trozo del EDF con todos los canales (lectura.py)
        ──► filtrarlo dos veces: banda de hoy y banda ancha (filtros.py)
        ──► cortar los clips y hacer la FFT de cada segundo (medidas.py)
        ──► las medidas de A, B, C y D (cada una con sus canales y sus bandas)
Cada BLOQUES_POR_PARTE bloques se guarda una parte (partes/parte_00000.npz). Si se corta, al volver a ejecutar sigue
por la primera parte que falte (y repite las que tuvieron fallos). Si cambian los clips o las recetas, se empieza de cero (lo dice la huella).
"""

import hashlib
import json
import shutil

import numpy as np
import pandas as pd

from tfm_comun.pruebas_entrada.bloques import bloques_lectura
from tfm_comun.pruebas_entrada.canales import filas_receta
from tfm_comun.pruebas_entrada.filtros import filtrar_banda
from tfm_comun.pruebas_entrada.lectura import FS, leer_trozo
from tfm_comun.pruebas_entrada.medidas import log_fft_segundos, medidas_de_lfft
from tfm_comun.pruebas_entrada.parametros import (BANDAS_DE, BANDAS_FILTRO_HZ, BANDAS_MEDIDAS_HZ,
                                                         BLOQUES_POR_PARTE, CALENTAR_S, RECETAS)

COLUMNAS_CLIPS = ['id_clip', 'patient', 'file', 'inicio_edf_s', 'segundos_validos']


def n_medidas(corpus, receta):
    """Cuántas medidas tiene una receta: 2 × bandas × canales (A = 160)."""
    r = RECETAS[receta]
    return 2 * len(BANDAS_DE[r['banda']]) * len(filas_receta(corpus, r['canales']))


def huella(clips, corpus, clip_s):
    """Un texto corto que cambia si cambian los clips, las recetas o la forma de medir (para saber si lo guardado vale)."""
    texto = json.dumps({'corpus': corpus, 'clip_s': clip_s, 'recetas': RECETAS, 'bandas': BANDAS_MEDIDAS_HZ,
                        'filtros': BANDAS_FILTRO_HZ, 'calentar_s': CALENTAR_S,
                        'clips': hashlib.md5('|'.join(clips.id_clip).encode()).hexdigest(),
                        'inicios': hashlib.md5(np.round(clips.inicio_edf_s.to_numpy(float), 3).tobytes()).hexdigest()},
                       sort_keys=True)
    return hashlib.md5(texto.encode()).hexdigest()[:16]


def cortar_clips(senal, leido_desde_s, inicios_edf_s, segundos_validos, clip_s, fs=FS):
    """Los clips de un bloque ya filtrado: (clips, canales, clip_s × fs) con ceros de relleno, y sus segundos reales."""
    largo = int(round(clip_s * fs))
    clips = np.zeros((len(inicios_edf_s), senal.shape[0], largo), dtype=np.float32)
    reales = np.zeros(len(inicios_edf_s))
    for i, (inicio, validos) in enumerate(zip(inicios_edf_s, segundos_validos)):
        a = int(round((inicio - leido_desde_s) * fs))
        n = min(int(round(validos * fs)), senal.shape[1] - a, largo)
        if a >= 0 and n > 0:
            clips[i, :, :n] = senal[:, a:a + n]
            reales[i] = n / fs
    return clips, reales


def medir_bloque(corpus, ruta_edf, bloque, clips, clip_s, agujas_hz=()):
    """Las medidas de las cuatro recetas para los clips de un bloque: {receta: array (clips del bloque, medidas)}."""
    g = clips.loc[bloque.posiciones]
    senal, validos, leido = leer_trozo(corpus, ruta_edf, bloque.desde_s, bloque.hasta_s)
    lfft = {}
    for banda in BANDAS_FILTRO_HZ:
        limpia = filtrar_banda(senal, FS, banda, validos, agujas_hz)
        trozos, reales = cortar_clips(limpia, leido, g.inicio_edf_s.to_numpy(float), g.segundos_validos.to_numpy(float), clip_s)
        lfft[banda] = log_fft_segundos(trozos, FS, reales)
    salida = {}
    for receta, r in RECETAS.items():
        espectro, frecuencias = lfft[r['banda']]
        salida[receta] = medidas_de_lfft(espectro, frecuencias, BANDAS_DE[r['banda']], filas_receta(corpus, r['canales']))
    return salida


def _con_fallos(ruta):
    """True si en una parte guardada hubo algún trozo de EDF que no se pudo leer (hay que repetirla)."""
    with np.load(ruta) as d:
        return len(d['errores']) > 0


def calcular_recetas(clips, corpus, ruta_edf_de, carpeta, clip_s, agujas_por_paciente=None, progreso=None):
    """Las medidas de las cuatro recetas para todos los clips, por partes y siguiendo donde se quedó.

    Parámetros:
        clips: una fila por clip con COLUMNAS_CLIPS (se usa su orden: la fila i de cada matriz es el clip i).
        ruta_edf_de: {fichero: ruta del EDF}. carpeta: dónde se guardan las partes.
        agujas_por_paciente: {paciente: [Hz]} de F02.06.CHB (solo 🧒 CHB-MIT). progreso: opcional (tqdm).
    Devuelve:
        (medidas, errores, info): {receta: float32 (clips, medidas)} con NaN en los clips que no se pudieron leer;
        tabla de errores (file, error); y cuántas partes se calcularon ahora y cuántas ya estaban.
    """
    clips = clips[COLUMNAS_CLIPS].reset_index(drop=True)
    agujas_por_paciente = agujas_por_paciente or {}
    ruta_partes, ruta_origen = carpeta / 'partes', carpeta / 'origen_medidas.json'
    mia = huella(clips, corpus, clip_s)
    if ruta_origen.exists() and json.loads(ruta_origen.read_text(encoding='utf-8')).get('huella') != mia:
        shutil.rmtree(ruta_partes, ignore_errors=True)                 # otros clips u otras recetas: de cero
    ruta_partes.mkdir(parents=True, exist_ok=True)
    ruta_origen.write_text(json.dumps({'huella': mia, 'corpus': corpus, 'clips': len(clips), 'recetas': RECETAS},
                                      indent=4, ensure_ascii=False), encoding='utf-8')

    bloques = bloques_lectura(clips, clip_s)
    partes = [bloques.iloc[i:i + BLOQUES_POR_PARTE] for i in range(0, len(bloques), BLOQUES_POR_PARTE)]
    hechas = ya = 0
    for k, parte in enumerate(partes if progreso is None else progreso(partes, desc='partes', unit='parte')):
        ruta = ruta_partes / f'parte_{k:05d}.npz'
        if ruta.exists() and not _con_fallos(ruta):
            ya += 1
            continue
        posiciones, por_receta, errores = [], {r: [] for r in RECETAS}, []
        for b in parte.itertuples(index=False):
            paciente = clips.patient.iloc[b.posiciones[0]]
            try:
                m = medir_bloque(corpus, ruta_edf_de[b.file], b, clips, clip_s, agujas_por_paciente.get(paciente, ()))
            except Exception as error:                                  # un EDF roto no para todo: se apunta
                errores.append(f'{b.file}|{type(error).__name__}: {error}'[:300])
                continue
            posiciones.append(b.posiciones)
            for r in RECETAS:
                por_receta[r].append(m[r])
        datos = {f'medidas_{r}': (np.concatenate(v) if v else np.empty((0, n_medidas(corpus, r)), np.float32))
                 for r, v in por_receta.items()}
        np.savez(ruta.with_suffix('.tmp.npz'), posiciones=np.concatenate(posiciones) if posiciones else np.empty(0, int),
                 errores=np.array(errores, dtype=str), **datos)
        ruta.with_suffix('.tmp.npz').replace(ruta)                     # nunca queda una parte a medias
        hechas += 1
    medidas, errores = juntar_partes(ruta_partes, len(clips), corpus, len(partes))
    return medidas, errores, {'bloques': len(bloques), 'partes': len(partes), 'calculadas ahora': hechas, 'ya estaban': ya}


def juntar_partes(ruta_partes, n_clips, corpus, n_partes):
    """Junta las partes guardadas en una matriz por receta (en el orden de los clips) y la tabla de errores."""
    medidas = {r: np.full((n_clips, n_medidas(corpus, r)), np.nan, dtype=np.float32) for r in RECETAS}
    errores = []
    for k in range(n_partes):
        with np.load(ruta_partes / f'parte_{k:05d}.npz') as d:
            for r in RECETAS:
                medidas[r][d['posiciones']] = d[f'medidas_{r}']
            errores += [e.split('|', 1) for e in d['errores']]
    return medidas, pd.DataFrame(errores, columns=['file', 'error'])
