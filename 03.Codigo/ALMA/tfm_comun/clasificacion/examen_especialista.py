"""Pasar el especialista en ausencias, ya entrenado, por unas crisis que no ha visto ningún modelo (F05.19.TUSZ).

Motivo para cambiar: que cambie cómo contestan juntos los 5 especialistas.

No se entrena ni se ajusta nada: los modelos y los listones son los que guardó F05.18.TUSZ.
    filas_de_examen()   una fila por clip: el inicio de la crisis a 0, 3, 6 y 9 s del principio, como en F05.08 y F05.18
    leer_clips()        su log-FFT y su ritmo, leídos del EDF. Se guardan.
    leer_especialista() los 5 modelos y sus listones
    preguntar_a_los_5() la media de los 5. Cada uno tiene su listón, así que antes se ponen en la misma escala: 0,5 = su listón
"""

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from tfm_comun.adaptador.log_fft import log_fft_clips
from tfm_comun.clasificacion import especialista_ausencias as ESP
from tfm_comun.clasificacion.crisis_flojas import _leer
from tfm_comun.clasificacion.parametros import POSICIONES_INICIO_S
from tfm_comun.clasificacion.ritmo_ausencias import ritmo_de_clips
from tfm_comun.senal.remuestreo import FS_OBJETIVO


def filas_de_examen(crisis):
    """crisis: crisis_id, split, patient, file, tipo, clase_tang e inicio_s."""
    f = pd.concat([crisis.assign(crisis_original=crisis.crisis_id, posicion_s=p, clip_desde_edf_s=crisis.inicio_s - p) for p in POSICIONES_INICIO_S])
    f = f[f.clip_desde_edf_s >= 0]
    f['crisis_id'] = f.crisis_original + '_p' + f.posicion_s.astype(int).map('{:02d}'.format)
    return f.assign(pliegue=0).sort_values('crisis_id').reset_index(drop=True)


def leer_clips(filas, edf_de, guardar_en, corpus='tusz', progreso=lambda x, **k: x):
    """(filas con segundos_validos, log-FFT, ritmo)."""
    ruta = guardar_en.with_suffix('.npz')
    if ruta.exists():
        d = np.load(ruta, allow_pickle=False)
        if np.array_equal(d['crisis_id'], filas.crisis_id.to_numpy(str)):
            return filas.assign(segundos_validos=d['segundos'], relleno=d['segundos'] < 12), d['lfft'], d['ritmo']
    lfft, ritmo, segundos = [None] * len(filas), [None] * len(filas), np.zeros(len(filas))
    for _, g in progreso(list(filas.groupby('crisis_original', sort=False)), desc='crisis'):
        x, validos = _leer(edf_de[g.file.iloc[0]], g.clip_desde_edf_s, corpus)
        for i, a, b, s in zip(g.index, log_fft_clips(x, FS_OBJETIVO, validos), ritmo_de_clips(x), validos):
            lfft[i], ritmo[i], segundos[i] = a, b, s
    lfft, ritmo = np.stack(lfft), np.stack(ritmo)
    np.savez(ruta, crisis_id=filas.crisis_id.to_numpy(str), lfft=lfft, ritmo=ritmo, segundos=segundos)
    return filas.assign(segundos_validos=segundos, relleno=segundos < 12), lfft, ritmo


def leer_especialista(carpeta):
    liston_de = pd.read_csv(carpeta / 'listones.csv').set_index('pliegue').liston.to_dict()
    modelos = {}
    for k in liston_de:
        modelos[int(k)] = XGBClassifier()
        modelos[int(k)].load_model(carpeta / f'especialista_pliegue_{k}.json')
    return modelos, {int(k): float(u) for k, u in liston_de.items()}


def cada_uno(modelos, liston_de, lfft, ritmo):
    """(clips, 5): lo seguro que está cada especialista, con su listón puesto en 0,5."""
    x = ESP.medidas(lfft, ritmo)
    p = {k: m.predict_proba(x)[:, 1] for k, m in modelos.items()}
    return np.stack([np.where(v >= liston_de[k], 0.5 + 0.5 * (v - liston_de[k]) / (1 - liston_de[k]), 0.5 * v / liston_de[k]) for k, v in p.items()], axis=1)


def preguntar_a_los_5(modelos, liston_de, lfft, ritmo):
    return cada_uno(modelos, liston_de, lfft, ritmo).mean(axis=1)


def con_especialista(notas, seguridad):
    """notas: las del modelo de ahora (media de sus 5 modelos), en el mismo orden."""
    return ESP.juntar(notas.assign(pliegue=0), seguridad, {0: 0.5})
