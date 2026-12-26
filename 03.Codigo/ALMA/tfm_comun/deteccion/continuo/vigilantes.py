"""
Dos vigilantes: juntar las alarmas de dos modelos (F04.11.TUSZ, desde el 2026-12-15).

Motivo para cambiar: que cambie cómo se juntan las alarmas de dos modelos o cómo se prueban sus reglas a la vez.

En sencillo: el vigilante A (el modelo final de F04.07.TUSZ) vigila todo; el B (XGBoost E1) es el que mejor ve las
ausencias. Suena la alarma si avisa cualquiera de los dos. Si los dos avisan del mismo momento, es UNA alarma (si no,
una falsa alarma de los dos contaría dos veces).

    unir()               -> las alarmas de A y B juntas: las que se solapan (o están a menos de fusion_s) son una.
    rejilla_vigilantes() -> las cifras de todas las parejas de reglas (A, B), y de A solo (B = ninguna).
    aplicar()            -> las alarmas y las cifras de una pareja de reglas.

Ejemplo cotidiano: dos detectores de humo en la misma casa; si pitan los dos por el mismo fuego, es un solo aviso.
"""

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from tfm_comun.deteccion.continuo.alarmas import alarmas, medir
from tfm_comun.deteccion.continuo.parametros import CLIP_S

COLUMNAS = ['file', 'inicio_s', 'fin_s', 'aviso_s', 'de_a', 'de_b']


def unir(al_a, al_b, fusion_s):
    """Las alarmas de A y de B juntas, con 'de_a' / 'de_b' = qué vigilante(s) avisaron.

    Una alarma de A y una de B del mismo fichero son la MISMA alarma si se solapan o (con fusion_s > 0) si están a menos
    de fusion_s una de otra. Las de un mismo vigilante no se vuelven a juntar entre sí: ya las juntó alarmas() con su
    regla. Así, con B vacío, salen exactamente las alarmas de A (y A solo se cuenta igual que en F04.07.TUSZ).
    """
    a = al_a.reset_index(drop=True)
    b = al_b.reset_index(drop=True)
    if len(b) == 0 or len(a) == 0:
        return pd.concat([a.assign(de_a=True, de_b=False), b.assign(de_a=False, de_b=True)],
                         ignore_index=True)[COLUMNAS].sort_values(['file', 'inicio_s']).reset_index(drop=True) \
            if len(a) + len(b) else pd.DataFrame(columns=COLUMNAS)
    # 1) Parejas A-B del mismo fichero que se tocan (o están a menos de fusion_s)
    cruce = a[['file', 'inicio_s', 'fin_s']].reset_index().merge(
        b[['file', 'inicio_s', 'fin_s']].reset_index(), on='file', suffixes=('_a', '_b'))
    hueco = np.maximum(cruce.inicio_s_b - cruce.fin_s_a, cruce.inicio_s_a - cruce.fin_s_b)
    cruce = cruce[(hueco < fusion_s) if fusion_s > 0 else (hueco <= 0)]
    # 2) Grupos: alarmas unidas por esas parejas (componentes conexas: A1-B1-A2 es una sola alarma)
    n = len(a) + len(b)
    grafo = coo_matrix((np.ones(len(cruce)), (cruce.index_a.to_numpy(), len(a) + cruce.index_b.to_numpy())), shape=(n, n))
    _, grupo = connected_components(grafo, directed=False)
    todas = pd.concat([a.assign(de_a=True, de_b=False), b.assign(de_a=False, de_b=True)], ignore_index=True)
    return (todas.groupby(grupo).agg(file=('file', 'first'), inicio_s=('inicio_s', 'min'), fin_s=('fin_s', 'max'),
                                     aviso_s=('aviso_s', 'min'), de_a=('de_a', 'any'), de_b=('de_b', 'any'))
            .sort_values(['file', 'inicio_s']).reset_index(drop=True)[COLUMNAS])


def aplicar(clips, nota_a, nota_b, crisis, horas, regla, salto_s, alarmas_b=None):
    """Las cifras de una pareja de reglas. regla: {'umbral_a', 'seguidos_a', 'umbral_b', 'seguidos_b', 'fusion_s'}
    (umbral_b = None: A solo). Devuelve (cifras, por_crisis, al_marcadas) como medir(), con 'alarmas_solo_b'.
    alarmas_b: si B no es un modelo con nota (p. ej. la firma de punta-onda), una función (regla_b, fusion_s) -> alarmas."""
    f = float(regla['fusion_s'])
    al = alarmas(clips, nota_a, regla['umbral_a'], int(regla['seguidos_a']), f, CLIP_S, salto_s)
    if regla.get('umbral_b') is not None and not pd.isna(regla.get('umbral_b')):
        al_b = (alarmas(clips, nota_b, regla['umbral_b'], int(regla['seguidos_b']), f, CLIP_S, salto_s) if alarmas_b is None
                else alarmas_b((regla['umbral_b'], regla['seguidos_b']), f))
        al = unir(al, al_b, f)
    else:
        al = al.assign(de_a=True, de_b=False)
    cifras, por_crisis, al = medir(al, crisis, horas)
    cifras['alarmas_solo_b'] = int((al.de_b & ~al.de_a).sum()) if len(al) else 0
    return cifras, por_crisis, al


def rejilla_vigilantes(clips, nota_a, nota_b, crisis, horas, umbrales_a, seguidos_a, umbrales_b, seguidos_b,
                       fusiones, salto_s, progreso=None, reglas_b=None, alarmas_b=None):
    """Las cifras de todas las parejas de reglas: una fila por (umbral_a, seguidos_a, umbral_b, seguidos_b, fusion_s).

    Incluye A solo (umbral_b = NaN): así la rejilla de A solo es la misma que la de F04.07.TUSZ.
    Las alarmas de cada regla se calculan una vez y luego solo se juntan (lo caro es recorrer los clips).
    La columna 'seguidos' (suma de los dos) solo sirve para desempatar a favor de lo más sencillo en elegir().
    reglas_b y alarmas_b: si B no es un modelo con nota, sus reglas [(umbral_b, seguidos_b), ...] y una función
    (regla_b, fusion_s) -> alarmas (entonces nota_b, umbrales_b y seguidos_b no se usan).
    """
    filas = []
    for f in fusiones:
        reglas_a = [(u, s) for u in umbrales_a for s in seguidos_a]
        reglas_de_b = reglas_b if reglas_b is not None else [(u, s) for u in umbrales_b for s in seguidos_b]
        al_a = {r: alarmas(clips, nota_a, r[0], r[1], f, CLIP_S, salto_s) for r in reglas_a}
        al_b = {r: (alarmas(clips, nota_b, r[0], r[1], f, CLIP_S, salto_s) if alarmas_b is None else alarmas_b(r, f))
                for r in reglas_de_b}
        for ra in (reglas_a if progreso is None else progreso(reglas_a, desc=f'fusión {f} s', leave=False)):
            for rb in [None] + reglas_de_b:
                al = al_a[ra].assign(de_a=True, de_b=False) if rb is None else unir(al_a[ra], al_b[rb], f)
                cifras, _, marcadas = medir(al, crisis, horas)
                filas.append({'umbral_a': ra[0], 'seguidos_a': ra[1],
                              'umbral_b': np.nan if rb is None else rb[0], 'seguidos_b': 0 if rb is None else rb[1],
                              'fusion_s': f, 'seguidos': ra[1] + (0 if rb is None else rb[1]), **cifras,
                              'alarmas_solo_b': int((marcadas.de_b & ~marcadas.de_a).sum()) if len(marcadas) else 0})
    return pd.DataFrame(filas)
