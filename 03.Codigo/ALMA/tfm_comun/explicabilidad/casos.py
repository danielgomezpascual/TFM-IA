"""Qué momentos del EEG se explican, elegidos con una regla fija (F06.01.TUSZ).

Motivo para cambiar: que cambie la regla con la que se eligen.

La regla evita escoger los más bonitos: siempre los primeros por orden de paciente, fichero y hora.
    acierto         -> el clip en el que saltó la alarma de la red + XGBoost, si al menos 6 s son de crisis
    falsa alarma    -> el clip en el que saltó una alarma que no toca ninguna crisis
    crisis perdida  -> el clip con la nota más alta de una crisis que no toca ninguna alarma (sin contar las ausencias)
    ausencia        -> el clip con la nota más alta de la primera ausencia que avisó la firma de punta-onda
"""

import numpy as np
import pandas as pd

from tfm_comun.deteccion.continuo.parametros import CLIP_S
from tfm_comun.explicabilidad import parametros as P

ACIERTO, FALSA, PERDIDA, AUSENCIA = 'acierto', 'falsa alarma', 'crisis perdida', 'ausencia'
RED_XGB, FIRMA = 'red + XGBoost', 'punta-onda'                      # como lo escribe detector.py en 'quien'
COLUMNAS = ['caso', 'patient', 'file', 'clip_desde_s', 'crisis_id', 'tipo', 'grupo', 'inicio_s', 'fin_s']


def _dentro(desde, c):
    """Segundos del clip que son de la crisis."""
    return min(desde + CLIP_S, c.fin_s) - max(desde, c.inicio_s)


def _basta(c):
    return min(P.MIN_CRISIS_EN_CLIP_S, 0.8 * (c.fin_s - c.inicio_s))


def _mejor_clip(clips_fichero, c):
    """El inicio del clip con la nota más alta dentro de la crisis, o None."""
    desde = clips_fichero.clip_desde_s.to_numpy(float)
    dentro = np.minimum(desde + CLIP_S, c.fin_s) - np.maximum(desde, c.inicio_s)
    vale = clips_fichero[(dentro >= _basta(c)) & (clips_fichero.segundos_validos.to_numpy(float) >= CLIP_S)]
    return None if vale.empty else float(vale.clip_desde_s.iloc[int(np.argmax(vale.nota.to_numpy()))])


def elegir_casos(alarmas, crisis, clips):
    """Una fila por momento que se explica (COLUMNAS y 'ejemplo': los 4 que se dibujan).

    alarmas: las de la función (F04.25.TUSZ). crisis: las anotadas. clips: file, patient, clip_desde_s, segundos_validos y nota.
    """
    paciente = clips.drop_duplicates('file').set_index('file').patient
    por_fichero = dict(tuple(clips.groupby('file')))
    crisis = crisis.sort_values(['patient', 'file', 'inicio_s'])
    de_fichero = dict(tuple(crisis.groupby('file')))
    alarmas = alarmas.assign(patient=alarmas.file.map(paciente)).sort_values(['patient', 'file', 'inicio_s'])
    filas, tocadas, tocadas_firma = [], set(), set()
    for a in alarmas.itertuples(index=False):
        suyas = [c for c in de_fichero.get(a.file, crisis.iloc[:0]).itertuples(index=False) if a.inicio_s < c.fin_s and a.fin_s > c.inicio_s]
        tocadas |= {c.crisis_id for c in suyas}
        if a.quien == FIRMA:
            tocadas_firma |= {c.crisis_id for c in suyas}
        if a.quien != RED_XGB:
            continue
        desde = float(a.aviso_s) - CLIP_S
        if not suyas:
            filas.append((FALSA, a.patient, a.file, desde, None, None, None, np.nan, np.nan))
            continue
        c = max(suyas, key=lambda c: _dentro(desde, c))
        if _dentro(desde, c) >= _basta(c):
            filas.append((ACIERTO, a.patient, a.file, desde, c.crisis_id, c.tipo, c.grupo, c.inicio_s, c.fin_s))
    for c in crisis.itertuples(index=False):
        que = AUSENCIA if c.grupo == 'ausencia' and c.crisis_id in tocadas_firma else PERDIDA if c.grupo != 'ausencia' and c.crisis_id not in tocadas else None
        if que and c.file in por_fichero:
            desde = _mejor_clip(por_fichero[c.file], c)
            if desde is not None:
                filas.append((que, c.patient, c.file, desde, c.crisis_id, c.tipo, c.grupo, c.inicio_s, c.fin_s))
    t = pd.DataFrame(filas, columns=COLUMNAS)
    tope = {ACIERTO: P.MAX_ACIERTOS_PACIENTE, FALSA: P.MAX_FALSAS_PACIENTE, PERDIDA: P.MAX_PERDIDAS_PACIENTE, AUSENCIA: 1}
    t = t[t.groupby(['caso', 'patient']).cumcount() < t.caso.map(tope)].reset_index(drop=True)
    # Los ejemplos: el primero de cada caso. El acierto y la crisis perdida, focales: son las que tienen un lugar con el que comparar
    vale = ~t.caso.isin([ACIERTO, PERDIDA]) | (t.grupo == 'focal')
    return t.assign(ejemplo=vale & ~t.caso.where(vale).duplicated())


def prohibido(fichero, alarmas, crisis):
    """[(inicio, fin)] de las crisis y alarmas de un fichero: de ahí no se coge calma para tapar."""
    return [(float(f.inicio_s), float(f.fin_s)) for t in (crisis, alarmas) for f in t[t.file == fichero].itertuples(index=False)]
