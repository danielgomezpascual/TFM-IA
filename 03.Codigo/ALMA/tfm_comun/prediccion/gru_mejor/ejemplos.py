"""
Más ⏳ para estudiar, y cuánto cuenta cada uno.

Motivo para cambiar: que cambie cómo se sacan ejemplos de una crisis o cuánto pesan.

Minutos solapados: cada clip guardado son 60 segundos seguidos, cada uno con su propio espectro. Juntando el final de un clip con el principio
del siguiente salen minutos nuevos (del segundo 15 al 75, del 30 al 90...). Son los mismos segundos, así que NO son crisis nuevas: es como
leer el mismo libro empezando por otra línea.
"""

import numpy as np
import pandas as pd

from tfm_comun.prediccion.gru_mejor import parametros as P

CLIP_S = 60


def solapar(clips, lfft, salto_s=P.SALTO_S):
    """Los minutos que faltan entre cada clip y el siguiente. clips: filas con id_clip, id_tramo, clip_desde_s, segundos_validos, t_s.

    lfft: (clips, 60, 16, 40), en el mismo orden. Devuelve (filas nuevas, sus lfft). Solo entre clips completos y seguidos del mismo tramo.
    """
    c = clips.reset_index(drop=True)
    lleno = c[c.segundos_validos >= CLIP_S]
    donde = {(t, round(d, 3)): i for i, t, d in zip(lleno.index, lleno.id_tramo, lleno.clip_desde_s)}
    pares = [(i, donde[(t, round(d + CLIP_S, 3))]) for i, t, d in zip(lleno.index, lleno.id_tramo, lleno.clip_desde_s) if (t, round(d + CLIP_S, 3)) in donde]
    filas, trozos = [], []
    if pares:
        uno, dos = map(np.array, zip(*pares))
        for s in range(salto_s, CLIP_S, salto_s):
            f = c.loc[uno]
            filas.append(f.assign(id_clip=f.id_clip + f'_mas{s}', t_s=f.t_s + s, clip_desde_s=f.clip_desde_s + s))
            trozos.append(np.concatenate([lfft[uno, s:], lfft[dos, :s]], axis=1))
    if not filas:
        return c.iloc[:0], lfft[:0]
    return pd.concat(filas, ignore_index=True), np.concatenate(trozos)


def pesos(filas):
    """Cuánto cuenta cada ejemplo: la calma, 1; los ⏳, de PESO_LEJOS (35 min antes) a PESO_CERCA (5 min antes)."""
    pre = (filas.clase == 'preictal').to_numpy()
    fin = (filas.t_s + filas.segundos_validos).where(pre).groupby(filas.crisis_id).transform('max')      # donde acaba el ⏳ de su crisis
    faltan = ((fin - filas.t_s - CLIP_S / 2) / 60).to_numpy(float)                                          # minutos hasta ese final
    return np.where(pre, np.clip(P.PESO_CERCA - (P.PESO_CERCA - P.PESO_LEJOS) * faltan / 30, P.PESO_LEJOS, P.PESO_CERCA), 1.0)
