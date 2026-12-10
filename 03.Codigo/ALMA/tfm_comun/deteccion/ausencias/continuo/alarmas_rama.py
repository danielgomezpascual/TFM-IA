"""
La regla de alarma con clips que se SOLAPAN (los del detector de ausencias: 4 s cada 2 s), y juntar las alarmas de dos
detectores en una sola lista.

Motivo para cambiar: que cambie cómo salen las alarmas del detector de ausencias o cómo se juntan las de dos detectores.

La regla es la misma de F03.07.TUSZ (deteccion/continuo/alarmas.alarmas): umbral, clips seguidos por encima y fusión.
Solo cambia la cuenta del tiempo, porque los clips se pisan:
    - Dos clips son "seguidos" si el segundo empieza 2 s después del primero (no 4).
    - Una alarma acaba donde acaba su último clip (2 s más tarde de lo que diría el salto) y se sabe al acabar el clip.
Ejemplo: clips en 100, 102 y 104 s por encima con 2 seguidos -> la alarma salta al acabar el de 102 (106 s) y dura de
102 a 108 s.
"""

import numpy as np
import pandas as pd

from tfm_comun.deteccion.ausencias import parametros as PA
from tfm_comun.deteccion.continuo.alarmas import alarmas

COLUMNAS_ALARMA = ['file', 'inicio_s', 'fin_s', 'aviso_s']


def juntar(al, fusion_s=0):
    """Junta las alarmas del mismo fichero que se pisan o están a menos de fusion_s segundos (la más temprana avisa)."""
    if al is None or len(al) == 0:
        return pd.DataFrame(columns=COLUMNAS_ALARMA)
    a = al[COLUMNAS_ALARMA].sort_values(['file', 'inicio_s']).reset_index(drop=True)
    fichero = a.file.to_numpy()
    inicio, fin = a.inicio_s.to_numpy(float), a.fin_s.to_numpy(float)
    nuevo = np.ones(len(a), bool)
    fin_acumulado = pd.Series(fin).groupby(fichero).cummax().to_numpy()      # lo más lejos que llega lo anterior
    nuevo[1:] = ~((fichero[1:] == fichero[:-1]) & (inicio[1:] < fin_acumulado[:-1] + fusion_s))
    grupo = np.cumsum(nuevo)
    return a.groupby(grupo).agg(file=('file', 'first'), inicio_s=('inicio_s', 'min'), fin_s=('fin_s', 'max'),
                                aviso_s=('aviso_s', 'min')).reset_index(drop=True)[COLUMNAS_ALARMA]


def alarmas_rama(clips, nota, umbral, seguidos, fusion_s, clip_s=PA.CLIP_S, salto_s=PA.SALTO_S):
    """Las alarmas del detector de ausencias: DataFrame (file, inicio_s, fin_s, aviso_s).

    Parámetros:
        clips: ordenados por fichero y tiempo (file, clip_desde_s), cada salto_s segundos. nota: en el mismo orden.
    """
    al = alarmas(clips, nota, umbral, seguidos, 0, clip_s=salto_s)          # rachas con el salto de 2 s
    if len(al) == 0:
        return pd.DataFrame(columns=COLUMNAS_ALARMA)
    extra = clip_s - salto_s                                                  # el último clip dura 4 s, no 2
    al = al.assign(fin_s=al.fin_s + extra, aviso_s=al.aviso_s + extra)
    return juntar(al, fusion_s)


def trocear(al, max_s):
    """Parte las alarmas de más de max_s segundos en trozos de max_s (cada trozo cuenta como una alarma).

    Por qué: con la cuenta "any-overlap", una alarma que no se apaga en todo el fichero "avisaría" todas sus crisis sin
    ninguna falsa alarma. Troceada, cada trozo que no toca una crisis es una falsa alarma: estar siempre sonando ya no
    sale gratis. El primer trozo avisa cuando avisaba la alarma; los demás, al empezar.
    """
    if len(al) == 0 or not max_s:
        return al.reset_index(drop=True)
    a = al.reset_index(drop=True)
    trozos = np.maximum(1, np.ceil((a.fin_s - a.inicio_s).to_numpy(float) / max_s - 1e-9)).astype(int)
    r = a.loc[a.index.repeat(trozos)].reset_index(drop=True)
    k = np.concatenate([np.arange(n) for n in trozos])
    inicio = r.inicio_s.to_numpy(float) + k * max_s
    r['fin_s'] = np.minimum(inicio + max_s, r.fin_s.to_numpy(float))
    r['aviso_s'] = np.where(k == 0, r.aviso_s.to_numpy(float), inicio)
    r['inicio_s'] = inicio
    return r[COLUMNAS_ALARMA]


def union(*listas):
    """Las alarmas de varios detectores juntas: suena si suena cualquiera (las que se pisan cuentan como una)."""
    partes = [a[COLUMNAS_ALARMA] for a in listas if a is not None and len(a)]
    return juntar(pd.concat(partes, ignore_index=True)) if partes else pd.DataFrame(columns=COLUMNAS_ALARMA)
