"""
Los dos modelos que NO ven el EEG. Si aciertan, el examen está dando pistas.

Motivo para cambiar: que cambie qué pistas se vigilan.

    momento  : solo el segundo de la grabación en que empieza el clip
    historia : solo cuántos minutos se han usado para "lo normal" y a qué distancia están
"""

import numpy as np


def medidas_control(clips, historia):
    """{control: medidas de cada clip}. clips: con 't_s', en el mismo orden que historia."""
    return {'momento': clips[['t_s']].to_numpy(np.float64) / 3600, 'historia': historia}
