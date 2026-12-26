"""
Los minutos DESPUÉS de cada crisis: hasta ahora no estaban en ningún examen.

Motivo para cambiar: que cambie qué minutos de después de una crisis se examinan.

La calma del examen está a 2 h o más de cualquier crisis, así que no se sabía qué hace el modelo justo después de una. Aquí no viene ninguna
otra (se exigen 2 h libres por delante): toda alarma es falsa. Cada minuto lo puntúa el modelo que NO estudió esa crisis.
"""

import numpy as np
import pandas as pd


def minutos_tras_crisis(rondas, crisis, edfs, tras_h):
    """Una fila por minuto grabado en las tras_h horas siguientes a la crisis del examen de cada ronda.

    rondas: patient, ronda, t_fin_s (el final de la crisis que se examina). crisis: TODAS las del niño (patient, t_inicio_s).
    edfs: patient, file, inicio (fecha y hora), t_inicio_s, t_fin_s.
    Se para antes si a menos de tras_h después del minuto empieza otra crisis. Devuelve las columnas del reparto que pide el examen.
    """
    filas = []
    for r in rondas.itertuples():
        siguientes = crisis.t_inicio_s[(crisis.patient == r.patient) & (crisis.t_inicio_s >= r.t_fin_s)]
        limite = (siguientes.min() if len(siguientes) else np.inf) - 3600 * tras_h
        t = r.t_fin_s + 60.0 * np.arange(int(60 * tras_h))
        t = t[t + 60 <= limite]
        for f in edfs[edfs.patient == r.patient].itertuples():
            dentro = t[(t >= f.t_inicio_s) & (t + 60 <= f.t_fin_s)]
            filas += [(r.patient, r.ronda, f.file, x, x - f.t_inicio_s, (x - r.t_fin_s) / 60, f.inicio) for x in dentro]
    m = pd.DataFrame(filas, columns=['patient', 'ronda', 'file', 't_s', 'inicio_edf_s', 'minuto_tras', 'inicio_fichero'])
    momento = pd.to_datetime(m.pop('inicio_fichero'), utc=True) + pd.to_timedelta(m.inicio_edf_s, unit='s')
    tramo = 'tras_' + m.patient + '_' + m.ronda.astype(str) + '_' + m.file
    return m.assign(hora=momento.dt.hour + momento.dt.minute / 60, id_tramo=tramo, id_clip=tramo + '_' + m.minuto_tras.astype(int).astype(str),
                    clase='interictal', papel='examen', usar=True, entrenar=False, peso_entreno=0.0, segundos_entreno=0.0, segundos_validos=60.0,
                    crisis_id=None, t_inicio_s=m.t_s, desde_s=0.0, clip_desde_s=0.0, t_fin_s=m.t_s + 60)


def con_examen_de(reparto, examen):
    """El estudio de cada ronda del reparto, con otro examen: así se puntúa con las mismas funciones de siempre."""
    estudio = reparto[reparto.entrenar & (reparto.peso_entreno > 0)].assign(usar=False)
    return pd.concat([estudio, examen.assign(esquema=estudio.esquema.iloc[0])], ignore_index=True)
