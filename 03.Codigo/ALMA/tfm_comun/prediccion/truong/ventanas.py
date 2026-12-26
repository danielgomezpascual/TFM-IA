"""
Qué ventanas de 30 s hacen falta de cada niño, y qué canales de Truong tiene en TODOS sus ficheros.

Motivo para cambiar: que cambie cómo se reparte un clip en ventanas o qué canales se admiten.

Cada clip del TFM (60 s) son dos ventanas: la primera y la segunda mitad. Si el clip está cortado, la ventana se corre hacia
atrás para que sean siempre 30 s de EEG de verdad (hacia atrás no se ve el futuro).
"""

import numpy as np
import pandas as pd

from tfm_comun.dataset.chbmit.canales import limpiar_nombre_canal
from tfm_comun.prediccion.truong import parametros as P


def canales_del_nino(edfs_nino):
    """Los canales de Truong que están en todos los ficheros del niño (si faltara en algunos, delataría el fichero)."""
    por_fichero = [{limpiar_nombre_canal(c) for c in str(canales).split(';')} for canales in edfs_nino.canales]
    return [c for c in P.CANALES if all(c in f for f in por_fichero)]


def ventanas_de_clips(clips):
    """Dos ventanas por clip. clips: id_clip, file, inicio_edf_s, segundos_validos.

    Devuelve: id_clip, file, mitad (0 o 1), inicio_s (segundo del EDF) y retraso_s (inicio respecto al del clip).
    """
    salida = []
    for mitad in (0, 1):
        fin_valido = clips.inicio_edf_s + clips.segundos_validos
        inicio = np.minimum(clips.inicio_edf_s + mitad * P.VENTANA_S, fin_valido - P.VENTANA_S).clip(lower=0)
        salida.append(pd.DataFrame({'id_clip': clips.id_clip, 'file': clips.file, 'mitad': mitad, 'inicio_s': inicio,
                                    'retraso_s': inicio - clips.inicio_edf_s}))
    return pd.concat(salida, ignore_index=True)


def ventanas_solapadas(clips_preictal):
    """Las ventanas ⏳ extra (una cada SALTO_PREICTAL_S), solo para estudiar. Necesita además 'fin_edf_s': el final de su ⏳.

    Devuelve lo mismo que ventanas_de_clips, con mitad = -1.
    """
    saltos = [s for s in np.arange(0, P.CLIP_S, P.SALTO_PREICTAL_S) if s % P.VENTANA_S]
    c = clips_preictal[clips_preictal.segundos_validos >= P.CLIP_S]
    v = pd.concat([pd.DataFrame({'id_clip': c.id_clip, 'file': c.file, 'mitad': -1, 'inicio_s': c.inicio_edf_s + s,
                                 'retraso_s': s, 'fin_edf_s': c.fin_edf_s}) for s in saltos], ignore_index=True)
    return v[v.inicio_s + P.VENTANA_S <= v.fin_edf_s + 1e-6].drop(columns='fin_edf_s').reset_index(drop=True)
