"""
Los modelos "tramposos": ven algo que NO es el aviso de una crisis. Si aciertan, hay que desconfiar.

Motivo para cambiar: que cambie qué pistas falsas se vigilan.

    historia        : cuántos minutos grabados hay antes (si falta más en una clase, delataría la clase)
    hora            : la hora del día
    crisis_anterior : cuánto hace de la última crisis (la calma se eligió a 2 h o más; el ⏳, no)
    sueno           : si está dormido o despierto
    tonto           : todo lo anterior junto. Un modelo de verdad tiene que ganarle
"""

import numpy as np

from tfm_comun.prediccion.contexto_largo import parametros as P
from tfm_comun.prediccion.contexto_largo.versiones import medidas_sueno


def horas_desde_crisis(clips, crisis):
    """Horas desde el final de la última crisis (de TODAS las del niño) hasta que empieza cada clip.

    clips: con patient y t_s. crisis: crisis_chbmit.csv (patient, t_fin_s). Sin ninguna antes: SIN_CRISIS_ANTERIOR_H.
    """
    fin = {n: np.sort(g.t_fin_s.to_numpy(float)) for n, g in crisis.groupby('patient')}
    horas = np.full(len(clips), float(P.SIN_CRISIS_ANTERIOR_H))
    for i, (n, t) in enumerate(zip(clips.patient, clips.t_s)):
        antes = np.searchsorted(fin.get(n, np.empty(0)), t + 1e-3, side='right')
        if antes:
            horas[i] = min((t - fin[n][antes - 1]) / 3600, P.SIN_CRISIS_ANTERIOR_H)
    return horas


def tablas_control(clips, h):
    """{control: array (clips, medidas)}. clips: con 'hora' (0-24) y 'horas_desde_crisis'. h: historia_de_todos()."""
    vuelta = 2 * np.pi * clips.hora.to_numpy(float) / 24               # las 23:59 y las 0:01 quedan juntas
    x = {'historia': h['n'], 'hora': np.stack([np.sin(vuelta), np.cos(vuelta)], axis=1),
         'crisis_anterior': clips[['horas_desde_crisis']].to_numpy(float), 'sueno': medidas_sueno(h)}
    x['tonto'] = np.concatenate(list(x.values()), axis=1)
    return {k: v.astype(np.float32) for k, v in x.items()}
