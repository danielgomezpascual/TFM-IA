"""Una pasada por todos los EDF: guarda el ritmo de todo el EEG y las medidas nuevas de los clips que entrenan.

Motivo para cambiar: que cambie cómo se recorren los ficheros o qué se guarda.

    <carpeta>/<paciente>.npz          un array por fichero: (ventanas, canales, 3) float16, una ventana cada 2 s
    <carpeta>/<paciente>_entreno.npz  x (clips, medidas nuevas), m (clips, 160) e id_clip de sus clips que entrenan
Las familias 1-3 de todo el EEG no se guardan: salen en segundos de las 160 medidas de F04.17.TUSZ.
"""

import json
import time

import numpy as np
import pandas as pd

from tfm_comun.deteccion.ausencias.senal import limpiar_edf
from tfm_comun.deteccion.calma.medidas import leer_paciente
from tfm_comun.deteccion.continuo.parametros import CLIP_S, DESCARTE_INICIO_S, SALTO_S
from tfm_comun.deteccion.continuo.recorrer import clips_de_segundos, por_segundo
from tfm_comun.deteccion.ritmo import parametros as P
from tfm_comun.deteccion.ritmo.medidas import medidas_nuevas
from tfm_comun.deteccion.ritmo.ventanas import ventanas_en
from tfm_comun.linea_base.medidas_clip import medidas_de_clips
from tfm_comun.senal.remuestreo import FS_OBJETIVO

INICIO_S = float(np.ceil(DESCARTE_INICIO_S / SALTO_S) * SALTO_S)      # el primer clip de cada fichero (recorrer.cortes_salto)
DENTRO_S = np.arange(0, CLIP_S, P.VENTANA_S)                          # 0, 4 y 8 s dentro del clip


def segundo_en_edf(filas):
    """En qué segundo del EDF empieza cada clip del reparto: principio de su tramo + 'clip_desde_s' dentro de él."""
    return (filas.inicio_s - filas.desde_s + filas.clip_desde_s).to_numpy(float)


def ventanas_fichero(senal):
    """El ritmo de todo el fichero: una ventana de 4 s cada 2 s desde INICIO_S. float16 (ventanas, canales, 3)."""
    ultimo = senal.shape[1] / FS_OBJETIVO - P.VENTANA_S
    return ventanas_en(senal, FS_OBJETIVO, np.arange(INICIO_S, ultimo + 1e-9, SALTO_S)).astype(np.float16)


def _medidas160(senal, desde_s, segundos, normalizacion, por_parte=300):
    """Las 160 medidas de clips que empiezan en cualquier instante (no solo en la rejilla), con la cuenta de siempre."""
    fs, largo = int(FS_OBJETIVO), int(CLIP_S * FS_OBJETIVO)
    a, partes = np.round(np.asarray(desde_s, float) * fs).astype(int), []
    for j in range(0, len(a), por_parte):
        i = a[j:j + por_parte, None] + np.arange(largo)
        x = np.where(i < senal.shape[1], senal[:, np.minimum(i, senal.shape[1] - 1)], 0)                # (canales, n, muestras)
        lfft, energia, _ = por_segundo(x.reshape(len(senal), -1))
        clips = clips_de_segundos(lfft, energia, np.arange(len(i)) * float(CLIP_S), np.asarray(segundos, float)[j:j + por_parte], CLIP_S)
        partes.append(medidas_de_clips(clips, normalizacion))
    return np.concatenate(partes)


def medidas_entreno(senal, desde_s, segundos, normalizacion):
    """(medidas nuevas, 160 medidas) de unos clips que entrenan, leyendo la señal en su momento exacto."""
    desde = np.asarray(desde_s, float)
    entero = np.full(len(desde), float(CLIP_S))
    m = _medidas160(senal, desde, segundos, normalizacion)
    antes = [_medidas160(senal, np.maximum(desde - s, INICIO_S), entero, normalizacion) for s in P.RETRASOS_S]
    ventanas = lambda d: np.stack([ventanas_en(senal, FS_OBJETIVO, d + x) for x in DENTRO_S], axis=1)
    v = ventanas(desde)
    v[(DENTRO_S + P.VENTANA_S)[None] > np.asarray(segundos, float)[:, None] + 1e-6] = np.nan                # fuera de lo que entrena
    return medidas_nuevas(m, antes, v, ventanas(np.maximum(desde - P.RETRASOS_S[0], INICIO_S))), m


def medidas_continuo(tabla, m, ritmo_de):
    """Las medidas nuevas de todos los clips de un paciente. tabla y m: de F04.17.TUSZ; ritmo_de: {fichero: ventanas}."""
    salida = None
    for f, i in tabla.groupby('file', sort=False).indices.items():
        desde, mf = tabla.clip_desde_s.to_numpy(float)[i], m[i]
        fila = lambda s: np.round((np.maximum(s, INICIO_S) - INICIO_S) / SALTO_S).astype(int)
        assert np.array_equal(fila(desde), np.arange(len(i))), f'Los clips de {f} no van de 2 en 2 s.'
        w = np.concatenate([np.asarray(ritmo_de[f], np.float32), np.full((1, 16, 3), np.nan, np.float32)])                        # la última: "no cabe"
        ventanas = lambda s: np.stack([w[np.minimum(fila(np.maximum(s, INICIO_S) + x), len(w) - 1)] for x in DENTRO_S], axis=1)
        x = medidas_nuevas(mf, [mf[fila(desde - s)] for s in P.RETRASOS_S], ventanas(desde), ventanas(desde - P.RETRASOS_S[0]))
        if salida is None:
            salida = np.empty((len(tabla), x.shape[1]), np.float32)
        salida[i] = x
    return salida


def leer_ritmo(carpeta, paciente):
    with np.load(carpeta / f'{paciente}.npz') as z:
        return {f: z[f] for f in z.files}


def leer_entreno(carpeta, pacientes):
    """(id_clip, medidas nuevas, 160 medidas) de los clips que entrenan de esos pacientes."""
    ids, xs, ms = [], [], []
    for p in pacientes:
        with np.load(carpeta / f'{p}_entreno.npz') as z:
            ids.append(z['id_clip']), xs.append(z['x']), ms.append(z['m'])
    return np.concatenate(ids), np.concatenate(xs), np.concatenate(ms)


def guardar_ritmo(ficheros, entreno, carpeta, huella, normalizacion, progreso=None):
    """Todos los pacientes, uno a uno (si se corta, sigue por donde iba).

    entreno: filas del reparto que entrenan, con 'segundo' (segundo_en_edf) y 'segundos'.
    Devuelve: (errores, minutos). Un paciente con algún fichero ilegible se reintenta la próxima vez.
    """
    inicio = time.perf_counter()
    carpeta.mkdir(parents=True, exist_ok=True)
    huella, ruta_huella = json.loads(json.dumps(huella, default=str)), carpeta / 'huella.json'
    if not (ruta_huella.exists() and json.loads(ruta_huella.read_text(encoding='utf-8')) == huella):
        for viejo in carpeta.glob('*.npz'):
            viejo.unlink()
        ruta_huella.write_text(json.dumps(huella, indent=4, ensure_ascii=False), encoding='utf-8')
    por_fichero = dict(tuple(entreno.groupby('file')))
    errores, grupos = [], list(ficheros.groupby('patient', sort=True))
    for paciente, g in (grupos if progreso is None else progreso(grupos, desc='pacientes', unit='paciente')):
        if (carpeta / f'{paciente}.npz').exists():
            continue
        ritmos, ids, xs, ms, fallos = {}, [], [], [], []
        for f in g.sort_values('file').itertuples(index=False):
            try:
                senal, _, _ = limpiar_edf(f.ruta_edf)
                ritmos[f.file] = ventanas_fichero(senal)
                if f.file in por_fichero:
                    t = por_fichero[f.file]
                    x, m = medidas_entreno(senal, t.segundo.to_numpy(), t.segundos.to_numpy(), normalizacion)
                    ids.append(t.id_clip.to_numpy(str)), xs.append(x), ms.append(m)
            except Exception as error:                          # un EDF roto no para todo: se apunta y se sigue
                fallos.append({'patient': paciente, 'file': f.file, 'error': f'{type(error).__name__}: {error}'})
        errores += fallos
        if not fallos:
            if ids:
                np.savez(carpeta / f'{paciente}_entreno.npz', id_clip=np.concatenate(ids), x=np.concatenate(xs), m=np.concatenate(ms))
            np.savez(carpeta / f'{paciente}.npz', **ritmos)      # el último: marca el paciente como hecho
    return pd.DataFrame(errores, columns=['patient', 'file', 'error']), (time.perf_counter() - inicio) / 60


def calma_con_ritmo(calma, carpeta_medidas, carpeta_ritmo, progreso=None):
    """(filas, 160 medidas, medidas nuevas) de los MISMOS clips de calma de F04.17.TUSZ."""
    filas, ms, xs = [], [], []
    grupos = list(calma.groupby('patient', sort=True))
    for p, g in (grupos if progreso is None else progreso(grupos, desc='calma', leave=False)):
        t, m = leer_paciente(carpeta_medidas, p)
        x = medidas_continuo(t, m, leer_ritmo(carpeta_ritmo, p))
        i = g[['file', 'clip_desde_s']].merge(t.reset_index()[['index', 'file', 'clip_desde_s']], on=['file', 'clip_desde_s'], how='left')['index']
        assert i.notna().all(), f'Faltan clips de calma de {p}.'
        i = i.to_numpy(int)
        filas.append(g), ms.append(m[i]), xs.append(x[i])
    return pd.concat(filas, ignore_index=True), np.concatenate(ms), np.concatenate(xs)
