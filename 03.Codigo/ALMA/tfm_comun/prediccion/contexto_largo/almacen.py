"""
Medir todos los EDF y guardarlos en disco, un .npz por fichero. Si se corta, al volver a ejecutar sigue por donde iba.

Motivo para cambiar: que cambie dónde o cómo se guardan los minutos.
"""

import json

import numpy as np
import pandas as pd

from tfm_comun.prediccion.contexto_largo import parametros as P
from tfm_comun.prediccion.contexto_largo.minutos import medir_edf


def _receta(agujas):
    return json.loads(json.dumps({'formato': P.FORMATO, 'bandas': P.BANDAS, 'husos': [P.HUSOS_HZ, P.COMPARAR_HUSOS_HZ],
                                  'puntas': [P.PUNTA_VECES, P.PUNTA_MIN_UV, P.PUNTA_SEPARACION_S], 'agujas': agujas}))


def medir_todos(edfs, ruta_edf_de, carpeta, agujas_por_nino, progreso=None):
    """Mide los EDF que falten. edfs: filas de edfs_chbmit.csv (patient, file, duracion_s).

    Devuelve (errores, info): tabla de ficheros que han fallado (file, error) y cuántos se han medido ahora o ya estaban.
    """
    carpeta.mkdir(parents=True, exist_ok=True)
    origen, receta = carpeta / 'receta.json', _receta(agujas_por_nino)
    if origen.exists() and json.loads(origen.read_text(encoding='utf-8')) != receta:
        for viejo in carpeta.glob('*.npz'):
            viejo.unlink()                                             # se medía otra cosa: de cero
    origen.write_text(json.dumps(receta, indent=4, ensure_ascii=False), encoding='utf-8')
    errores, ahora, ya = [], 0, 0
    filas = list(edfs[['patient', 'file', 'duracion_s']].itertuples(index=False))
    for f in (filas if progreso is None else progreso(filas, desc='EDF', unit='EDF')):
        ruta = carpeta / f'{f.file}.npz'
        if ruta.exists():
            ya += 1
            continue
        try:
            datos = medir_edf(ruta_edf_de[f.file], f.duracion_s, agujas_por_nino.get(f.patient, ()))
        except Exception as error:                                     # se apunta y se sigue; el notebook para después
            errores.append((f.file, f'{type(error).__name__}: {error}'[:300]))
            continue
        temporal = carpeta / f'{f.file}.tmp'
        with open(temporal, 'wb') as salida:
            np.savez(salida, **datos)
        temporal.replace(ruta)                                         # nunca queda un fichero a medias
        ahora += 1
    return pd.DataFrame(errores, columns=['file', 'error']), {'medidos ahora': ahora, 'ya estaban': ya}


def leer_nino(edfs_nino, carpeta):
    """Los minutos de un niño, ordenados en SU línea de tiempo ('t_s': segundos desde su primer fichero)."""
    partes = []
    for f in edfs_nino.sort_values('t_inicio_s').itertuples():
        with np.load(carpeta / f'{f.file}.npz') as d:
            partes.append({'t_s': f.t_inicio_s + d['inicio_s'], **{k: d[k] for k in ('nivel', 'sueno', 'puntas')}})
    return {k: np.concatenate([p[k] for p in partes]) for k in partes[0]}
