"""
Recortes desplazados (aumento de datos): más ejemplos de las crisis de un paciente cortando sus clips unos segundos
más tarde.

Motivo para cambiar: que cambie cómo se cortan los clips desplazados o cuándo cuentan como crisis.

En sencillo: es como hacer varias fotos de la misma escena moviendo un poco la cámara. Un clip son 12 segundos; si
se junta con el clip siguiente (24 s seguidos) se pueden sacar clips de 12 s que empiezan 3, 6 y 9 s más tarde. Son
datos REALES, no inventados: solo cambia dónde se corta.

Se puede hacer sin volver a la señal porque cada clip guarda la log-FFT de CADA SEGUNDO por separado (F02.05): un
clip desplazado 3 s son los segundos 3-11 de un clip y los 0-2 del siguiente. Solo se juntan dos clips si son del
mismo fichero, seguidos en el tiempo y completos (12 s).
Un recorte cuenta como ⚡ si tiene al menos MIN_SEGUNDOS_CRISIS de crisis (como los clips que enseñan, aprender.py).
"""

import numpy as np
import pandas as pd

from tfm_comun.deteccion.continuo.parametros import CLIP_S
from tfm_comun.deteccion.por_paciente.parametros import MIN_SEGUNDOS_CRISIS, PASO_RECORTE_S


def parejas_con_crisis(clips, posiciones_sesiones):
    """Las parejas de clips seguidos (i, i+1) de esas posiciones en las que alguno tiene crisis.

    Parámetros:
        clips: los clips en continuo, en orden (alarmas.ordenar()). posiciones_sesiones: posiciones de las sesiones
            con las que se afina.
    Devuelve: array (n, 2) de posiciones.
    """
    p = np.asarray(sorted(posiciones_sesiones))
    if len(p) < 2:
        return np.empty((0, 2), dtype=int)
    a, b = p[:-1], p[1:]
    f = clips.file.to_numpy()
    desde = clips.clip_desde_s.to_numpy(float)
    seg = clips.segundos_validos.to_numpy(float)
    crisis = clips.segundos_crisis.to_numpy(float)
    ok = ((b == a + 1) & (f[a] == f[b]) & np.isclose(desde[b] - desde[a], CLIP_S)
          & (seg[a] >= CLIP_S - 1e-6) & (seg[b] >= CLIP_S - 1e-6) & ((crisis[a] > 0) | (crisis[b] > 0)))
    return np.stack([a[ok], b[ok]], axis=1)


def recortes(clips, lfft_pareja, parejas, crisis, paso_s=PASO_RECORTE_S, min_crisis_s=MIN_SEGUNDOS_CRISIS):
    """Los recortes ⚡ de unas parejas de clips.

    Parámetros:
        lfft_pareja: (n, 2, pasos, 16, 40) los clips de cada pareja (sin normalizar).
        crisis: tabla de crisis (file, inicio_s, fin_s).
    Devuelve: (lfft (m, pasos, 16, 40), filas (patient, file, clip_desde_s, segundos_validos, segundos_crisis)).
    """
    pasos = lfft_pareja.shape[2] if len(lfft_pareja) else 0
    de_fichero = {k: g[['inicio_s', 'fin_s']].to_numpy(float) for k, g in crisis.groupby('file')}
    trozos, filas = [], []
    for k, (a, _) in enumerate(parejas):
        seguidos = np.concatenate([lfft_pareja[k, 0], lfft_pareja[k, 1]], axis=0)     # 24 segundos seguidos
        fichero, desde = clips.file.iat[a], float(clips.clip_desde_s.iat[a])
        for d in range(int(paso_s), pasos, int(paso_s)):
            t0, t1 = desde + d, desde + d + CLIP_S
            c = de_fichero.get(fichero, np.empty((0, 2)))
            solape = float(np.clip(np.minimum(t1, c[:, 1]) - np.maximum(t0, c[:, 0]), 0, None).sum()) if len(c) else 0.0
            if solape >= min_crisis_s:
                trozos.append(seguidos[d:d + pasos])
                filas.append({'patient': clips.patient.iat[a], 'file': fichero, 'clip_desde_s': t0,
                              'segundos_validos': float(CLIP_S), 'segundos_crisis': solape})
    if not trozos:
        forma = (0, *lfft_pareja.shape[2:]) if len(lfft_pareja) else (0,)
        return np.empty(forma, dtype=np.float16), pd.DataFrame(columns=['patient', 'file', 'clip_desde_s',
                                                                         'segundos_validos', 'segundos_crisis'])
    return np.stack(trozos).astype(np.float16), pd.DataFrame(filas)
