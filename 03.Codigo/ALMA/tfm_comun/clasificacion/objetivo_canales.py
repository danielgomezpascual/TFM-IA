"""Dónde ocurre la crisis, segundo a segundo y canal a canal, según las anotaciones de 🏥 TUSZ (F05.14.TUSZ).

Motivo para cambiar: que cambie cómo se convierten las anotaciones por canal en lo que aprende la red.

Para cada clip de 12 s sale una rejilla de 12 segundos × 16 canales: 1 si TUSZ marcó crisis en ese canal durante al
menos medio segundo de ese segundo, y 0 si no.
SOLO es lo que la red tiene que adivinar mientras aprende. Nunca entra en la red como dato: la marca de los canales y
la etiqueta las puso la misma persona (F05.13.TUSZ), así que dárselas en el examen sería chivarle la respuesta.
"""

import numpy as np

from tfm_comun.dataset.canales import CANALES_BIPOLARES_COMUNES
from tfm_comun.dataset.tusz.anotaciones import leer_anotaciones

PARTE_MINIMA_DEL_SEGUNDO = 0.5


def canales_en_crisis(clips, edf_de, pasos=12, progreso=lambda x, **k: x):
    """Rejilla (clips, pasos, 16) de 0 y 1, en el orden de `clips`.

    Parámetros:
        clips: tabla con 'file' y 'clip_desde_edf_s' (segundo del EDF en que empieza el clip).
        edf_de: {fichero: ruta} de indice_edf(). progreso: p. ej. tqdm.
    """
    clips = clips.reset_index(drop=True)
    rejilla = np.zeros((len(clips), pasos, len(CANALES_BIPOLARES_COMUNES)), dtype=np.float32)
    posicion = {c: i for i, c in enumerate(CANALES_BIPOLARES_COMUNES)}
    for fichero, del_fichero in progreso(clips.groupby('file'), desc='Leyendo los canales marcados'):
        marcas = leer_anotaciones(edf_de[fichero])
        marcas = marcas[(marcas.label != 'bckg') & marcas.channel.isin(posicion)]
        desde = del_fichero.clip_desde_edf_s.to_numpy(float)[:, None] + np.arange(pasos)      # (clips, pasos)
        for canal, del_canal in marcas.groupby('channel'):
            cubierto = np.zeros_like(desde)
            for m in del_canal.itertuples():
                cubierto += np.clip(np.minimum(desde + 1, m.stop_time) - np.maximum(desde, m.start_time), 0, None)
            rejilla[del_fichero.index.to_numpy(), :, posicion[canal]] = cubierto >= PARTE_MINIMA_DEL_SEGUNDO
    return rejilla
