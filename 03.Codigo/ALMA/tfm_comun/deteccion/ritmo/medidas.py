"""Las seis familias de medidas nuevas de cada clip (se añaden a las 160 de siempre).

Motivo para cambiar: que cambie qué se le cuenta a XGBoost sobre el ritmo y la evolución.

    1. cambio    : cuánto sube o baja cada banda y canal frente a hace 12, 24 y 36 s (con signo).
    2. lado      : diferencia izquierda-derecha, y cuántos canales cambian a la vez.
    3. musculo   : si lo que sube son solo las bandas rápidas.
    4. ritmo     : regularidad de cada canal en las 3 ventanas de 4 s del clip.
    5. deriva    : la frecuencia del ritmo y cómo cambia (dentro del clip y frente a hace 12 s); igual la amplitud.
    6. extension : cuántos canales llevan EL MISMO ritmo que el más rítmico, y cuántos no se explican por un solo
                   electrodo suelto (que ensucia todos los canales que lo usan).
Todo mira solo al pasado: lo último que se usa es el final del propio clip.
"""

import warnings

import numpy as np

from tfm_comun.dataset.canales import CANALES_BIPOLARES_COMUNES as CANALES
from tfm_comun.deteccion.ritmo import parametros as P
from tfm_comun.linea_base.parametros import BANDAS_CLIP_HZ

BANDAS = list(BANDAS_CLIP_HZ)
IZQUIERDA, DERECHA = [0, 1, 2, 3, 8, 9, 10, 11], [4, 5, 6, 7, 12, 13, 14, 15]     # mismo orden: parejas homólogas
ELECTRODOS = sorted({e for c in CANALES for e in c.split('-')})
USA = np.array([[e in c.split('-') for c in CANALES] for e in ELECTRODOS])         # (electrodos, canales)


def nombres():
    """{familia: nombres de sus columnas}, en el orden de medidas_nuevas()."""
    r = P.RETRASOS_S
    return {
        'cambio': [f'cambio{s}_{b}_{c}' for s in r for b in BANDAS for c in CANALES],
        'lado': [f'izq_der_{b}_{CANALES[i]}' for b in BANDAS for i in IZQUIERDA]
                + [f'{que}{s}_{b}' for que in ('suben', 'bajan') for s in r for b in BANDAS],
        'musculo': [f'rapido_lento_{c}' for c in CANALES] + ['solo_rapido', 'rapido_temporal'],
        'ritmo': [f'{q}_{c}' for q in ('regular_media', 'regular_min') for c in CANALES],
        'deriva': [f'{q}_{c}' for q in ('frecuencia', 'deriva_clip', 'deriva_12', 'amplitud_clip') for c in CANALES],
        'extension': ['canales_ritmicos', 'canales_ritmicos_cambio', 'ritmicos_izq_der', 'mismo_ritmo', 'mismo_ritmo_sin_electrodo',
                      'lider_frecuencia', 'lider_regular', 'lider_deriva', 'lider_amplitud', 'lider_rapido_lento'],
    }


def columnas():
    return [c for v in nombres().values() for c in v]


def _media(x, eje):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', category=RuntimeWarning)
        return np.nanmean(x, axis=eje)


def medidas_nuevas(m, m_antes, v, v_antes):
    """(n, medidas nuevas) float32.

    m: (n, 160) las de siempre. m_antes: lista de (n, 160), una por retraso de RETRASOS_S.
    v, v_antes: (n, 3, canales, 3) el ritmo de las 3 ventanas del clip y de las del clip de hace 12 s.
    """
    n, nc = len(m), len(CANALES)
    nivel = lambda x: np.asarray(x, np.float32)[:, :len(BANDAS) * nc].reshape(n, len(BANDAS), nc)
    a = nivel(m)
    cambios = np.stack([a - nivel(x) for x in m_antes], axis=1)                       # (n, retrasos, bandas, canales)
    b = {k: i for i, k in enumerate(BANDAS)}
    rapido = (a[:, b['beta']] + a[:, b['gamma']]) / 2 - (a[:, b['delta']] + a[:, b['theta']]) / 2
    c12 = cambios[:, 0]
    sube_rapido = (c12[:, b['beta']] + c12[:, b['gamma']]) / 2 >= P.CAMBIO_LOG
    solo_rapido = sube_rapido & ((c12[:, b['delta']] + c12[:, b['theta']]) / 2 < P.CAMBIO_LENTO_LOG)
    temporales = list(range(8))
    rapido_temporal = _media(a[:, b['gamma']][:, temporales], 1) - _media(a[:, b['gamma']][:, 8:], 1)

    f, r, amp = v[..., 0], v[..., 1], v[..., 2]                                       # (n, 3, canales)
    fm, rm = _media(f, 1), _media(r, 1)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', category=RuntimeWarning)
        rmin = np.nanmin(r, axis=1)
    deriva, amp_clip = f[:, 2] - f[:, 0], amp[:, 2] - amp[:, 0]
    deriva_12 = fm - _media(v_antes[..., 0], 1)
    ritmicos, antes = rm >= P.REGULAR, _media(v_antes[..., 1], 1) >= P.REGULAR
    lider = np.argmax(np.where(np.isfinite(rm), rm, -1), axis=1)
    del_lider = lambda x: np.take_along_axis(x, lider[:, None], axis=1)
    f_lider = del_lider(fm)
    igual = ritmicos & (np.abs(fm - f_lider) <= P.MISMA_FRECUENCIA * f_lider)         # NaN -> False
    peor_electrodo = (igual[:, None, :] & USA[None]).sum(axis=2).max(axis=1)
    extension = [ritmicos.sum(1), ritmicos.sum(1) - antes.sum(1), ritmicos[:, IZQUIERDA].sum(1) - ritmicos[:, DERECHA].sum(1),
                 igual.sum(1), igual.sum(1) - peor_electrodo, f_lider[:, 0], del_lider(rm)[:, 0], del_lider(deriva)[:, 0],
                 del_lider(amp_clip)[:, 0], del_lider(rapido)[:, 0]]
    partes = [cambios.reshape(n, -1), (a[:, :, IZQUIERDA] - a[:, :, DERECHA]).reshape(n, -1),
              (cambios >= P.CAMBIO_LOG).sum(3).reshape(n, -1), (cambios <= -P.CAMBIO_LOG).sum(3).reshape(n, -1),
              rapido, solo_rapido.sum(1)[:, None], rapido_temporal[:, None], rm, rmin, fm, deriva, deriva_12, amp_clip,
              np.stack(extension, axis=1)]
    return np.concatenate([np.asarray(p, np.float32).reshape(n, -1) for p in partes], axis=1)
