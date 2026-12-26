"""
En qué segundo de su EDF empieza cada clip, y la comprobación de que ese segundo está bien.

Motivo para cambiar: que cambie cómo se guarda la posición de un clip en el reparto final (F02.06) o en su nombre.

En sencillo, con un ejemplo real (chb15_35):
    el TRAMO de calma empieza en el segundo 1480 del EDF           (está en el nombre del clip)
    el TROZO que se usa empieza 900 s después: segundo 2380        inicio_s = 2380 · desde_s = 900
    el CLIP empieza 1140 s después del principio del TRAMO         clip_desde_s = 1140
    -> el clip empieza en 1480 + 1140 = 2620, que es  inicio_s - desde_s + clip_desde_s
inicio_s ya lleva sumado desde_s. Si se suma clip_desde_s sin restarlo, esos 900 s se cuentan DOS veces y se lee otro
momento del EEG, o más allá del final del fichero (fallo de la primera ejecución de F03.00.CHB, 2026-12-21).
"""

import numpy as np

from tfm_comun.clasificacion.clip_ancho import inicio_en_edf

TOLERANCIA_INICIO_S = 0.01     # el nombre del clip guarda milisegundos: más de esto ya no es redondeo


def inicio_clip_edf(filas):
    """Segundo del EDF en que empieza cada clip de unas filas del reparto final (F02.06)."""
    return filas.inicio_s - filas.desde_s + filas.clip_desde_s


def comprobar_inicios(clips):
    """Para el notebook si algún clip no empieza donde dice su nombre. Devuelve cuántos clips se han comprobado.

    Parámetros:
        clips: una fila por clip con 'id_clip' e 'inicio_edf_s'.
    """
    segun_nombre = clips.id_clip.map(inicio_en_edf).to_numpy(float)
    bien = np.abs(clips.inicio_edf_s.to_numpy(float) - segun_nombre) <= TOLERANCIA_INICIO_S
    assert bien.all(), (f'{int((~bien).sum())} de {len(clips)} clips no empiezan donde dice su nombre '
                        f'(p. ej. {clips.id_clip[~bien].iloc[0]}): se leería otro momento del EDF.')
    return len(clips)
