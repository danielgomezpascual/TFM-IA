"""
Las 160 medidas de cada clip de 4 s (las mismas de la línea base de todo el TFM), calculadas fichero a fichero.

Motivo para cambiar: que cambie cómo se calculan o se guardan las medidas de la rama de las ausencias.

Son las de linea_base/medidas_clip.py: nivel y variación de 5 bandas (delta, theta, alfa, beta, gamma) en los 16
canales. Con clips de 4 s, la "variación" mira cómo cambia cada banda en esos 4 segundos. La punta-onda de 3 Hz cae en
la banda delta (1-3 Hz), así que no hace falta una medida nueva para verla.

Se calculan por .npy (cada uno es un fichero o un tramo, de pocos MB) para no cargar los ~155.000 clips a la vez.
"""

import numpy as np

from tfm_comun.linea_base.medidas_clip import medidas_de_clips, nombres_medidas


def calcular(carpeta, tabla, normalizaciones, progreso=None):
    """{normalizacion: array float32 (clips, 160)} en el MISMO orden que `tabla` (columnas 'ruta_clips' y 'fila')."""
    salida = {n: np.full((len(tabla), len(nombres_medidas())), np.nan, dtype=np.float32) for n in normalizaciones}
    grupos = list(tabla.assign(_pos=np.arange(len(tabla))).groupby('ruta_clips', sort=False))
    for ruta, g in (grupos if progreso is None else progreso(grupos)):
        lfft = np.load(carpeta / ruta)[g.fila.to_numpy()]
        for n in normalizaciones:
            salida[n][g._pos.to_numpy()] = medidas_de_clips(lfft, n)
    return salida
