"""
Idea 2: ¿cuánto se aleja este minuto de la calma normal del niño?

Motivo para cambiar: que cambie qué se entiende por "raro".

En sencillo: se aprende cómo es la calma del niño y se mide lo raro que es cada minuto. NO aprende nada de las crisis: supone que raro = más riesgo.
Se mira de dos maneras y se hace la media:
    - Los ritmos: la calma se resume en 10 patrones. Si un minuto no se puede dibujar bien con ellos, es raro.
    - Los canales: cuánto se parecen entre sí los 16 canales (su covarianza). Se mide a qué distancia está de lo normal, con la distancia
      log-euclídea, que es la adecuada para estas tablas (parte de lo que se llama geometría riemanniana).
"""

import numpy as np
import pandas as pd

from tfm_comun.linea_base.por_ronda import COLUMNAS_NOTA, tiempo_clip
from tfm_comun.prediccion.cuatro_ideas import parametros as P
from tfm_comun.red.clips.reparto_final import filas_entrenar, filas_examinar

_ARRIBA = np.triu_indices(16)


def canales_de_un_minuto(onda, segundos, fs):
    """136 números: el logaritmo de la covarianza de los 16 canales. onda: (16, muestras) en µV."""
    if segundos < P.MIN_SEGUNDOS:
        return np.full(len(_ARRIBA[0]), np.nan, np.float32)
    x = np.asarray(onda[:, :int(segundos * fs + 1e-6)], np.float64)
    c = np.cov(x)
    c = (1 - P.ENCOGER) * c + P.ENCOGER * max(np.trace(c) / 16, 1e-6) * np.eye(16)     # sin esto, un canal plano rompería el logaritmo
    valores, vectores = np.linalg.eigh(c)
    logaritmo = (vectores * np.log(np.maximum(valores, 1e-9))) @ vectores.T
    peso = np.where(_ARRIBA[0] == _ARRIBA[1], 1, np.sqrt(2))                           # los de fuera de la diagonal cuentan dos veces
    return (logaritmo[_ARRIBA] * peso).astype(np.float32)


def _distancias(calma, otros):
    """Las dos rarezas de `otros`, aprendiendo lo normal en `calma`. Cada uno: (ritmos, canales)."""
    ritmos, canales = calma
    tipico = np.nan_to_num(np.nanmedian(ritmos, axis=0))
    rellenar = lambda x: np.where(np.isfinite(x), x, tipico)
    media, desviacion = rellenar(ritmos).mean(0), rellenar(ritmos).std(0) + 1e-6
    escala = lambda x: (rellenar(x) - media) / desviacion
    _, _, patrones = np.linalg.svd(escala(ritmos), full_matrices=False)
    patrones = patrones[:P.COMPONENTES]
    z = escala(otros[0])
    d_ritmos = np.linalg.norm(z - (z @ patrones.T) @ patrones, axis=1)
    normal = np.nanmean(canales, axis=0)
    d_canales = np.linalg.norm(np.where(np.isfinite(otros[1]), otros[1], normal) - normal, axis=1)
    return np.stack([d_ritmos, d_canales], axis=1)


def notas_rareza(reparto, ritmos, canales, posicion):
    """De 0 (de lo más normal de su calma de estudio) a 1 (de lo más raro). La calma de estudio se puntúa por bloques: nadie se compara consigo mismo."""
    partes = []
    for _, r in reparto.groupby(['patient', 'ronda'], sort=False):
        e, x = filas_entrenar(r), filas_examinar(r)
        calma = e[e.clase != 'preictal'].assign(cuando=lambda d: tiempo_clip(d)).sort_values('cuando')
        fila_c, fila_x = posicion.loc[calma.id_clip].to_numpy(), posicion.loc[x.id_clip].to_numpy()
        trozo = lambda f: (ritmos[f], canales[f])
        bloque = np.arange(len(fila_c)) * P.BLOQUES // len(fila_c)
        propias = np.concatenate([_distancias(trozo(fila_c[bloque != b]), trozo(fila_c[bloque == b])) for b in range(P.BLOQUES)])
        suyas = _distancias(trozo(fila_c), trozo(fila_x))
        lugar = [np.searchsorted(np.sort(propias[:, k]), suyas[:, k], side='right') / len(propias) for k in range(2)]
        partes.append(x.assign(t_s=tiempo_clip(x), t_fin_tramo_s=x.t_fin_s, nota=np.mean(lugar, axis=0))[COLUMNAS_NOTA])
    return pd.concat(partes, ignore_index=True)
