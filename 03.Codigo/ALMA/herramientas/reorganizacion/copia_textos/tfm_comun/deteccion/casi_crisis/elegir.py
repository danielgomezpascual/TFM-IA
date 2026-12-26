"""
Elegir los casi crisis en el EEG continuo de 🔵 train (F03.09.TUSZ).

Motivo para cambiar: que cambie la regla para decidir qué clips son casi crisis.

La regla, en sencillo: clips que el detector actual puntúa alto (como si fueran crisis), lejos de cualquier crisis
anotada (para no coger por error el final de una crisis mal anotada) y sin artefactos enormes. Si un paciente tiene
muchos, solo los de nota más alta.
"""

import numpy as np
import pandas as pd

from tfm_comun.deteccion.casi_crisis.parametros import (MARGEN_CRISIS_S, MAX_CASI_POR_PACIENTE, NOTA_MINIMA_CASI,
                                                        PICO_MAX_UV, PICO_MIN_UV)


def distancia_a_crisis(clips, crisis):
    """Segundos entre cada clip y la crisis más cercana de su MISMO fichero (0 si se tocan; inf si no hay crisis).

    Devuelve: (distancia, lado): array de segundos y array de texto ('antes', 'después', 'dentro' o 'sin crisis'):
    si el clip está antes o después de esa crisis.
    """
    desde = clips.clip_desde_s.to_numpy(float)
    hasta = desde + clips.segundos_validos.to_numpy(float)
    distancia = np.full(len(clips), np.inf)
    lado = np.full(len(clips), 'sin crisis', dtype=object)
    posicion = pd.Series(np.arange(len(clips)), index=clips.index)
    for f, c in crisis.groupby('file'):
        en = posicion[clips.file == f].to_numpy()
        if not len(en):
            continue
        for cr in c.itertuples():
            antes = np.clip(cr.inicio_s - hasta[en], 0, None)          # el clip acaba antes de que empiece la crisis
            despues = np.clip(desde[en] - cr.fin_s, 0, None)            # el clip empieza después de que acabe
            d = np.maximum(antes, despues)
            mejor = d < distancia[en]
            distancia[en[mejor]] = d[mejor]
            lado[en[mejor]] = np.where(d[mejor] == 0, 'dentro', np.where(antes[mejor] > 0, 'antes', 'después'))
    return distancia, lado


def elegir_casi(clips, nota, crisis, nota_minima=NOTA_MINIMA_CASI, margen_s=MARGEN_CRISIS_S,
                max_por_paciente=MAX_CASI_POR_PACIENTE, pico_max_uv=PICO_MAX_UV, pico_min_uv=PICO_MIN_UV):
    """Los casi crisis: una fila por clip elegido (las columnas de `clips` + nota, distancia_s, lado).

    Parámetros:
        clips: los clips del continuo de 🔵 train (F03.06: file, patient, clip_desde_s, segundos_validos, clase, pico_uv...).
        nota: la nota del detector actual para cada clip (mismo orden). crisis: las crisis de esos ficheros.
    """
    distancia, lado = distancia_a_crisis(clips, crisis)
    t = clips.assign(nota=np.asarray(nota, dtype=np.float32), distancia_s=distancia, lado=lado)
    pico = t.pico_uv.to_numpy(float)
    vale = ((t.clase == 'interictal').to_numpy() & (t.nota.to_numpy() >= nota_minima) & (distancia > margen_s)
            & (pico <= pico_max_uv) & (pico >= pico_min_uv))
    t = t[vale].sort_values(['patient', 'nota'], ascending=[True, False])
    t = t.groupby('patient', sort=False).head(max_por_paciente)
    return t.sort_values(['file', 'clip_desde_s']).reset_index(drop=True)
