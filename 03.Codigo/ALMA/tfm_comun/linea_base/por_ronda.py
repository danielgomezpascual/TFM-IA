"""
Un modelo por ronda de cada niño (🧒 CHB-MIT): aprende con el ESTUDIO y pone nota a cada clip del EXAMEN.

Motivo para cambiar: que cambie cómo se entrena o se puntúa cada ronda.

Imagen: fase_03_prediccion/chbmit/img/un_modelo_por_ronda.png

En sencillo: cada ronda es un examen distinto (F02.03.CHB). Se entrena un XGBoost NUEVO solo con el estudio de esa
ronda (con los pesos de F02.06, que igualan ⏳ y 💤) y se le pide una nota de 0 a 1 para cada clip del examen:
cuanto más alta, más "se acerca una crisis". El modelo nunca ve el examen al aprender.
"""

import numpy as np
import pandas as pd

from tfm_comun.linea_base.parametros import AJUSTES_XGBOOST, SEMILLA_LINEA_BASE
from tfm_comun.prediccion.modelos import xgboost_arboles
from tfm_comun.red.clips.reparto_final import filas_entrenar, filas_examinar

COLUMNAS_NOTA = ['esquema', 'patient', 'ronda', 'id_clip', 'id_tramo', 'clase', 'crisis_id', 'file', 't_s',
                 'segundos', 't_fin_tramo_s', 'clip_desde_s', 'nota']


def tiempo_clip(filas):
    """Segundo del niño en que empieza cada clip: inicio de su tramo (tiempo del niño) + dónde empieza dentro del tramo."""
    return filas.t_inicio_s + filas.clip_desde_s


def puntuar_rondas(reparto, medidas, posicion, esquema, clase_positiva='preictal', ajustes=AJUSTES_XGBOOST,
                   semilla=SEMILLA_LINEA_BASE, progreso=None):
    """Entrena un modelo por (niño, ronda) y puntúa su examen.

    Parámetros:
        reparto: reparto_final_chbmit.csv (F02.06). medidas: array (clips, 160) de una normalización.
        posicion: Serie {id_clip: fila de `medidas`}. esquema: 'deja_una_fuera' o 'solo_pasado'.
        progreso: opcional (tqdm) para ver el avance.

    Devuelve:
        (notas, ganancias):
            notas: una fila por clip del examen y ronda (columnas COLUMNAS_NOTA). nota = 0-1.
            ganancias: array (rondas, 160): cuánto usó cada modelo cada medida (suma 1 en cada ronda).
    """
    estudio = filas_entrenar(reparto, esquema=esquema)
    examen = filas_examinar(reparto, esquema=esquema, papel='examen')
    rondas = estudio[['patient', 'ronda']].drop_duplicates().sort_values(['patient', 'ronda']).to_numpy()
    estudio_por = estudio.groupby(['patient', 'ronda']).indices
    examen_por = examen.groupby(['patient', 'ronda']).indices
    notas, ganancias = [], []
    for paciente, ronda in (rondas if progreso is None else progreso(rondas)):
        clave = (paciente, ronda)
        if clave not in examen_por:
            continue
        e = estudio.iloc[estudio_por[clave]]
        x = examen.iloc[examen_por[clave]]
        y = (e.clase == clase_positiva).to_numpy(int)
        if y.min() == y.max():          # sin las dos clases no se puede aprender (F02.06 lo evita)
            continue
        # 1) Aprender con el estudio (con sus pesos)
        modelo = xgboost_arboles.crear(ajustes, semilla)
        modelo.fit(medidas[posicion.loc[e.id_clip].to_numpy()], y, sample_weight=e.peso.to_numpy())
        # 2) Poner nota al examen
        nota = modelo.predict_proba(medidas[posicion.loc[x.id_clip].to_numpy()])[:, 1]
        notas.append(x.assign(esquema=esquema, t_s=tiempo_clip(x), t_fin_tramo_s=x.t_fin_s, nota=nota)[COLUMNAS_NOTA])
        ganancias.append(xgboost_arboles.pesos_explicativos(modelo))
    if not notas:
        return pd.DataFrame(columns=COLUMNAS_NOTA), np.empty((0, medidas.shape[1]))
    return pd.concat(notas, ignore_index=True), np.vstack(ganancias)
