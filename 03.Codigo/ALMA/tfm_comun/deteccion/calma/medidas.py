"""Las 160 medidas de XGBoost de TODO el EEG (un clip cada 2 s), guardadas una vez por paciente.

Motivo para cambiar: que cambie cómo se guardan las medidas del examen en continuo.

F04.06.TUSZ calculaba estas medidas, ponía la nota y las tiraba. Guardarlas ocupa ~1,5 GB, pero así probar otro XGBoost
cuesta minutos en vez de volver a leer todos los EDF. Es la MISMA cuenta que F04.06.TUSZ (recorrer.py).

    <carpeta>/<paciente>.npy   (clips, 160) float32
    <carpeta>/<paciente>.csv   file, clip_desde_s, segundos_validos, pico_uv, dudoso (mismo orden)
"""

import json
import time

import numpy as np
import pandas as pd

from tfm_comun.deteccion.ausencias.dudosos import descargas_senal, tocan
from tfm_comun.deteccion.ausencias.senal import limpiar_edf
from tfm_comun.deteccion.continuo.parametros import CLIP_S, DESCARTE_INICIO_S
from tfm_comun.deteccion.continuo.recorrer import clips_de_segundos, cortes_salto, picos_de_segundos, por_segundo
from tfm_comun.linea_base.medidas_clip import medidas_de_clips
from tfm_comun.senal.remuestreo import FS_OBJETIVO


def medidas_fichero(ruta_edf, normalizacion, buscar_dudosos, por_parte=2000):
    """(tabla de clips, medidas (clips, 160)) de un EDF entero."""
    senal, _, _ = limpiar_edf(ruta_edf)
    cortes = cortes_salto(senal.shape[1] / FS_OBJETIVO)
    desde, validos = cortes.desde_s.to_numpy(), cortes.segundos_validos.to_numpy()
    lfft_s, energia, pico = por_segundo(senal)
    x = [medidas_de_clips(clips_de_segundos(lfft_s, energia, desde[i:i + por_parte], validos[i:i + por_parte], CLIP_S), normalizacion)
         for i in range(0, len(desde), por_parte)]
    dudoso = np.zeros(len(desde), bool)
    if buscar_dudosos and len(desde):
        dudoso = np.asarray(tocan(desde, CLIP_S, descargas_senal(senal, FS_OBJETIVO, descarte_inicio_s=DESCARTE_INICIO_S)), bool)
    tabla = pd.DataFrame({'clip_desde_s': desde, 'segundos_validos': validos, 'pico_uv': picos_de_segundos(pico, desde, validos), 'dudoso': dudoso})
    return tabla, np.concatenate(x).astype(np.float32) if x else np.empty((0, 160), np.float32)


def guardar_medidas(ficheros, carpeta, huella, normalizacion, sin_crisis, progreso=None):
    """Todos los pacientes, uno a uno (si se corta, sigue por donde iba). sin_crisis: en ellos se buscan las dudosas.

    Devuelve: (errores, minutos). Un paciente con algún fichero ilegible no se da por hecho: se reintenta la próxima vez.
    """
    inicio = time.perf_counter()
    carpeta.mkdir(parents=True, exist_ok=True)
    huella, ruta_huella = json.loads(json.dumps(huella, default=str)), carpeta / 'huella.json'
    if not (ruta_huella.exists() and json.loads(ruta_huella.read_text(encoding='utf-8')) == huella):
        for viejo in [*carpeta.glob('*.csv'), *carpeta.glob('*.npy')]:
            viejo.unlink()
        ruta_huella.write_text(json.dumps(huella, indent=4, ensure_ascii=False), encoding='utf-8')
    errores, grupos = [], list(ficheros.groupby('patient', sort=True))
    for paciente, g in (grupos if progreso is None else progreso(grupos, desc='pacientes', unit='paciente')):
        if (carpeta / f'{paciente}.csv').exists():
            continue
        tablas, medidas, fallos = [], [], []
        for f in g.sort_values('file').itertuples(index=False):
            try:
                t, x = medidas_fichero(f.ruta_edf, normalizacion, paciente in sin_crisis)
                tablas.append(t.assign(file=f.file))
                medidas.append(x)
            except Exception as error:                          # un EDF roto no para todo: se apunta y se sigue
                fallos.append({'patient': paciente, 'file': f.file, 'error': f'{type(error).__name__}: {error}'})
        errores += fallos
        if not fallos:
            np.save(carpeta / f'{paciente}.npy', np.concatenate(medidas))
            pd.concat(tablas, ignore_index=True).to_csv(carpeta / f'{paciente}.csv', index=False)   # el último: lo marca como hecho
    return pd.DataFrame(errores, columns=['patient', 'file', 'error']), (time.perf_counter() - inicio) / 60


def leer_paciente(carpeta, paciente):
    """(tabla, medidas) de un paciente, en el mismo orden."""
    return pd.read_csv(carpeta / f'{paciente}.csv'), np.load(carpeta / f'{paciente}.npy')
