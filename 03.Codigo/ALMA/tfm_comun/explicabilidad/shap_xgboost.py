"""SHAP en XGBoost: cuánto empuja cada medida hacia "crisis" o hacia "calma" (F06.01.TUSZ).

Motivo para cambiar: que cambie cómo se reparte la decisión de XGBoost entre sus medidas o cómo se agrupan.

En sencillo: es como repartir la cuenta de una cena entre los que han ido. La decisión de XGBoost es la suma de lo que pone cada
medida: positivo empuja hacia "crisis" y negativo hacia "calma". No hace falta la librería shap: XGBoost ya lo calcula exacto.

Son 594 medidas, demasiadas para leerlas una a una: se suman por familia, por ritmo (banda) y por zona de la cabeza.
"""

import numpy as np
import pandas as pd
import xgboost as xgb

from tfm_comun.dataset.canales import CANALES_BIPOLARES_COMUNES as CANALES
from tfm_comun.deteccion.ritmo.medidas import nombres as nombres_ritmo
from tfm_comun.explicabilidad import parametros as P
from tfm_comun.linea_base.medidas_clip import nombres_medidas
from tfm_comun.linea_base.parametros import BANDAS_CLIP_HZ, MEDIDAS

FAMILIAS = {'nivel': 'fuerza de cada ritmo', 'variacion': 'cuánto varía en los 12 s', 'cambio': 'cambio frente a hace 12-36 s',
            'lado': 'izquierda frente a derecha', 'musculo': 'rápido frente a lento', 'ritmo': 'regularidad del ritmo',
            'deriva': 'frecuencia y cómo cambia', 'extension': 'cuántos canales a la vez'}
SIN_BANDA, SIN_ZONA = 'sin banda propia', 'toda la cabeza'


def fichas():
    """Una fila por medida: medida, familia, banda y zona, en el orden en que las recibe XGBoost."""
    zona_de = {CANALES[i]: z for z, canales in P.ZONAS.items() for i in canales}
    familia = [f for f in MEDIDAS for _ in range(len(BANDAS_CLIP_HZ) * len(CANALES))]
    medidas = list(nombres_medidas())
    for f, columnas in nombres_ritmo().items():
        familia += [f] * len(columnas)
        medidas += columnas
    # 'suben12_delta', 'bajan12_delta'... cuentan canales: en medidas.py van con 'lado', pero aquí se leen mejor con 'extension'
    familia = ['extension' if m.startswith(('suben', 'bajan')) else f for f, m in zip(familia, medidas)]
    t = pd.DataFrame({'medida': medidas, 'familia': [FAMILIAS[f] for f in familia]})
    t['banda'] = [next((p for p in m.split('_') if p in BANDAS_CLIP_HZ), SIN_BANDA) for m in medidas]
    t['zona'] = [SIN_ZONA if m.startswith('izq_der') else zona_de.get(m.split('_')[-1], SIN_ZONA) for m in medidas]
    return t


def valores(modelos, x):
    """(shap (n, medidas), punto de partida (n,), error). Media de los 5 XGBoost, en puntos.

    modelos: {pliegue: XGBoost}. error: la mayor diferencia entre la suma de SHAP y lo que contesta el modelo (tiene que ser ~0).
    """
    datos, partes, errores = xgb.DMatrix(np.asarray(x, np.float32)), [], []
    for m in modelos.values():
        c = m.get_booster().predict(datos, pred_contribs=True)
        errores.append(np.abs(c.sum(axis=1) - m.get_booster().predict(datos, output_margin=True)).max())
        partes.append(c)
    media = np.mean(partes, axis=0)
    return media[:, :-1], media[:, -1], float(max(errores))


def por_grupo(shap, fichas_, columna):
    """La suma de SHAP de cada familia, banda o zona: tabla (casos, grupos)."""
    return pd.DataFrame(np.asarray(shap, float)).T.groupby(fichas_[columna].to_numpy(), sort=False).sum().T
