"""El reflejo izquierda <-> derecha de los 16 canales comunes (aumento de datos de Tang et al.).

Motivo para cambiar: que cambien los canales comunes o cómo se reflejan.

Imagen: fase_03/img/reflejo_16_canales.png

Como si la cabeza se mirara en un espejo: FP1-F7 (izquierda) pasa a ser FP2-F8 (derecha) y al revés. Una crisis
que empieza a la izquierda "empieza" a la derecha y sigue siendo creíble: así la red no aprende "el lado".
En los 16 canales comunes (dataset/canales.py) todos los canales tienen su espejo exacto, y en el espectro no
importa el signo: basta con cambiar unas filas por otras.
"""

import numpy as np

from tfm_comun.dataset.canales import CANALES_BIPOLARES_COMUNES
from tfm_comun.red.aumentos.reflejo_hemisferios import electrodo_espejo


def espejo_canales(canales=CANALES_BIPOLARES_COMUNES):
    """Para cada canal, qué canal ocupa su sitio al reflejar: ['FP1-F7', ...] -> array [4, 5, 6, 7, 0, ...]."""
    posicion = {c: k for k, c in enumerate(canales)}
    origen = []
    for canal in canales:
        a, c = canal.split('-')
        espejo = f'{electrodo_espejo(a)}-{electrodo_espejo(c)}'
        assert espejo in posicion, f'El canal {canal} no tiene espejo ({espejo}) entre los canales comunes.'
        origen.append(posicion[espejo])
    return np.array(origen)


ORIGEN_ESPEJO_COMUN = espejo_canales()
