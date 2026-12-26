"""Qué dice el EEG durante cada aviso, con las medidas YA guardadas (no se lee ningún EDF).

Motivo para cambiar: que cambie qué se resume del EEG de un aviso.

    F04.17.TUSZ · medidas_continuo/<paciente>.npy|.csv   las 160 medidas de cada clip
    F04.18.TUSZ · ritmo/<paciente>.npz                   el ritmo de cada ventana de 4 s
De ahí salen las 434 medidas de ritmo y evolución de cada clip (ritmo/medidas.py), que se resumen en 79 (la media entre
canales), y se hace la media de los clips de cada ventana. Una ventana va del clip que empieza en desde_s al que empieza
en hasta_s, los dos incluidos: nunca mira más allá.
"""

import warnings

import numpy as np
import pandas as pd

from tfm_comun.deteccion.calma.medidas import leer_paciente
from tfm_comun.deteccion.falsas import parametros as P
from tfm_comun.deteccion.ritmo import parametros as PR
from tfm_comun.deteccion.ritmo.medidas import BANDAS, CANALES, nombres
from tfm_comun.deteccion.ritmo.recorrer import leer_ritmo, medidas_continuo

DIAGNOSTICO = ['canales_musculo', 'canales_lentas', 'canales_todo']       # frente a lo normal del paciente ENTERO: mira al futuro
SENAL = ['pico_uv', 'dudoso']


def _trozos():
    """{familia: dónde están sus columnas} en la salida de medidas_nuevas()."""
    cortes = np.cumsum([0, *[len(v) for v in nombres().values()]])
    return {k: slice(a, b) for k, a, b in zip(nombres(), cortes, cortes[1:])}


def nombres_resumen():
    """Las 79 columnas de resumir(), en orden."""
    n, pares = nombres(), [f'{s}_{b}' for s in PR.RETRASOS_S for b in BANDAS]
    return ([f'cambio{p}_media' for p in pares] + [f'cambio{p}_max' for p in pares] + [f'asimetria_{b}' for b in BANDAS]
            + n['lado'][len(BANDAS) * 8:] + ['rapido_lento', 'solo_rapido', 'rapido_temporal', 'regularidad'] + n['extension'])


def resumir(x):
    """De las 434 medidas de cada clip a 79: las mismas familias, sin decir en qué canal."""
    t, n = _trozos(), len(x)
    cambio = x[:, t['cambio']].reshape(n, len(PR.RETRASOS_S) * len(BANDAS), len(CANALES))
    lado, musculo, regular = x[:, t['lado']], x[:, t['musculo']], x[:, t['ritmo']][:, :len(CANALES)]
    corte = len(BANDAS) * 8                                                # 8 parejas izquierda-derecha por banda
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', category=RuntimeWarning)           # un clip sin señal da NaN: XGBoost lo admite
        partes = [np.nanmean(cambio, 2), np.nanmax(cambio, 2), np.nanmean(np.abs(lado[:, :corte]).reshape(n, len(BANDAS), 8), 2), lado[:, corte:],
                  np.nanmean(musculo[:, :len(CANALES)], 1)[:, None], musculo[:, len(CANALES):], np.nanmean(regular, 1)[:, None], x[:, t['extension']]]
    return np.concatenate(partes, axis=1).astype(np.float32)


def frente_a_lo_normal(m):
    """(n, 3): en cuántos canales sube solo lo rápido, solo lo lento o todo, frente a la mediana de ese paciente."""
    nivel = m[:, :len(BANDAS) * len(CANALES)].reshape(len(m), len(BANDAS), len(CANALES))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', category=RuntimeWarning)
        d = nivel - np.nanmedian(nivel, axis=0, keepdims=True)
    b = {k: i for i, k in enumerate(BANDAS)}
    rapido, lento = (d[:, b['beta']] + d[:, b['gamma']]) / 2, (d[:, b['delta']] + d[:, b['theta']]) / 2
    sube = lambda v: v >= P.SUBE_LOG
    quieta = lambda v: v < P.QUIETA_LOG
    return np.stack([(sube(rapido) & quieta(lento)).sum(1), (sube(lento) & quieta(rapido)).sum(1), (sube(rapido) & sube(lento)).sum(1)], axis=1)


def medidas_de_ventanas(ventanas, carpeta_medidas, carpeta_ritmo, progreso=None):
    """Una fila por ventana (el mismo índice que `ventanas`): las 79 del resumen, DIAGNOSTICO y SENAL.

    ventanas: patient, file, desde_s y hasta_s. SENAL: el pico más alto y si toca una descarga dudosa (en F04.17.TUSZ
    las dudosas solo se buscaron en pacientes sin crisis: en los demás sale siempre 0).
    """
    columnas = nombres_resumen() + DIAGNOSTICO
    salida = np.full((len(ventanas), len(columnas) + len(SENAL)), np.nan, np.float32)
    v = ventanas.reset_index(drop=True)
    grupos = list(v.groupby('patient', sort=True))
    for p, g in (grupos if progreso is None else progreso(grupos, desc='medidas', unit='paciente')):
        tabla, m = leer_paciente(carpeta_medidas, p)
        diagnostico = frente_a_lo_normal(m)                                # con todo el EEG del paciente
        usa = tabla.file.isin(g.file.unique()).to_numpy()                  # lo demás, solo en los ficheros con ventanas
        tabla, m, diagnostico = tabla[usa].reset_index(drop=True), m[usa], diagnostico[usa]
        x = np.concatenate([resumir(medidas_continuo(tabla, m, leer_ritmo(carpeta_ritmo, p))), diagnostico], axis=1)
        pico, dudoso, desde = tabla.pico_uv.to_numpy(float), tabla.dudoso.to_numpy(float), tabla.clip_desde_s.to_numpy(float)
        donde = tabla.groupby('file', sort=False).indices
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', category=RuntimeWarning)
            for i, f, a, b in zip(g.index, g.file, g.desde_s, g.hasta_s):
                filas = donde[f]
                d = desde[filas]
                filas = filas[(d >= a - 1e-6) & (d <= b + 1e-6)]
                if len(filas):
                    salida[i] = np.r_[np.nanmean(x[filas], axis=0), pico[filas].max(), dudoso[filas].max()]
    return pd.DataFrame(salida, columns=columnas + SENAL, index=ventanas.index)
