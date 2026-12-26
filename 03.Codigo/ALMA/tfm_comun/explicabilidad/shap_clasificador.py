"""SHAP en los XGBoost del clasificador: qué medidas empujan hacia cada tipo de crisis (F06.02.TUSZ).

Motivo para cambiar: que cambie cómo se reparte la decisión del clasificador entre sus medidas.

Hay dos XGBoost distintos y cada uno decide una cosa:
    focal_generalizada()   el general, con 160 medidas. Positivo empuja hacia generalizada y negativo hacia focal
    especialista()         el de ausencias, con 175 medidas. Positivo empuja hacia ausencia
Es el cálculo exacto de XGBoost, como en shap_xgboost.py. Para sumar por grupos, shap_xgboost.por_grupo().
"""

import numpy as np
import pandas as pd
import xgboost as xgb

from tfm_comun.clasificacion.ritmo_ausencias import MEDIAS, NOMBRES as NOMBRES_RITMO, PREGUNTA
from tfm_comun.dataset.canales import CANALES_BIPOLARES_COMUNES as CANALES
from tfm_comun.explicabilidad import parametros as P
from tfm_comun.linea_base.medidas_clip import nombres_medidas
from tfm_comun.linea_base.parametros import BANDAS_CLIP_HZ

FUERZA, VARIA = 'fuerza de cada ritmo', 'cuánto varía en los 12 s'
PUNTA_ONDA = 'medidas de punta-onda'


def fichas():
    """Una fila por medida del general: medida, familia, banda, zona y grupo (familia y banda juntas), en su orden."""
    zona_de = {CANALES[i]: z for z, canales in P.ZONAS.items() for i in canales}
    t = pd.DataFrame({'medida': nombres_medidas()})
    partes = t.medida.str.split('_', n=2)
    return t.assign(familia=partes.str[0].map({'nivel': FUERZA, 'variacion': VARIA}), banda=partes.str[1], zona=partes.str[2].map(zona_de),
                    grupo=partes.str[0].map({'nivel': 'fuerza', 'variacion': 'cuánto varía'}) + ' · ' + partes.str[1])


def fichas_especialista():
    """Lo mismo para el especialista: las 160 de forma y las 15 de ritmo. 'grupo' es la pregunta que responde cada una."""
    forma = fichas().assign(grupo=lambda d: 'forma del EEG: ' + d.banda)
    ritmo = pd.DataFrame({'medida': NOMBRES_RITMO, 'familia': PUNTA_ONDA, 'banda': 'punta-onda (2-5 Hz)', 'zona': 'toda la cabeza'})
    base = ritmo.medida.str.replace('_media', '', regex=False).where(ritmo.medida.isin([f'{m}_media' for m in MEDIAS]), ritmo.medida)
    ritmo['grupo'] = base.map({**PREGUNTA, 'parte_del_clip': '¿cuánto rato dura el ritmo?'})
    t = pd.concat([forma, ritmo], ignore_index=True)
    assert t.grupo.notna().all() and set(forma.banda) == set(BANDAS_CLIP_HZ)
    return t


def _media(modelos, x, reparto):
    datos, partes, errores = xgb.DMatrix(np.asarray(x, np.float32)), [], []
    for m in modelos:
        c, margen = m.get_booster().predict(datos, pred_contribs=True), m.get_booster().predict(datos, output_margin=True)
        c, margen = reparto(c), reparto(margen)
        errores.append(np.abs(c.sum(axis=1) - margen).max())
        partes.append(c)
    media = np.mean(partes, axis=0)
    return media[:, :-1], media[:, -1], float(max(errores))


def focal_generalizada(clasificador, x):
    """(shap (n, 160), punto de partida (n,), error). En puntos: positivo, hacia generalizada."""
    cf, gn = (clasificador.clases.index(c) for c in ('CF', 'GN'))
    return _media([m.xgboost for m in clasificador.modelos.values()], x, lambda a: a[:, gn] - a[:, cf])


def especialista(clasificador, x):
    """(shap (n, 175), punto de partida (n,), error). En puntos: positivo, hacia ausencia."""
    return _media(clasificador.especialistas.values(), x, lambda a: a)
