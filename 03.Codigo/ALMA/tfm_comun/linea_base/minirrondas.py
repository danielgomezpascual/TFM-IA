"""
Minirrondas: notas DENTRO del estudio de cada ronda, para elegir la forma de alarmar sin mirar el examen (F03.03.CHB).

Motivo para cambiar: que cambie cómo se parte el estudio o cómo se entrena en cada minirronda.

Imagen: fase_03_prediccion/chbmit/img/minirrondas_eleccion.png

En sencillo: el estudio de una ronda tiene varias crisis (cada una con su ⏳ y sus piezas de 💤: su "pliegue").
Como en un examen de prueba, se deja fuera una crisis del estudio, se entrena un XGBoost con las demás y se pone nota
a la que quedó fuera. Se repite con cada crisis del estudio. Con esas notas, eleccion_alarma.py elige la forma de
alarmar de la ronda. El examen de la ronda no se toca en ningún momento.
"""

import numpy as np
import pandas as pd

from tfm_comun.linea_base.parametros import AJUSTES_XGBOOST, SEMILLA_LINEA_BASE
from tfm_comun.linea_base.por_ronda import tiempo_clip
from tfm_comun.prediccion.modelos import xgboost_arboles
from tfm_comun.red.clips.reparto_final import filas_entrenar

COLUMNAS_INTERNAS = ['esquema', 'patient', 'ronda', 'pliegue_interno', 'clase', 'id_tramo', 'pieza', 't_s', 'segundos', 'nota']


def notas_internas(reparto, medidas, posicion, esquema, clase_positiva='preictal', ajustes=AJUSTES_XGBOOST,
                   semilla=SEMILLA_LINEA_BASE, progreso=None):
    """Notas de las minirrondas de todas las rondas de un esquema.

    Parámetros: los de por_ronda.puntuar_rondas().
    Devuelve: una fila por clip del estudio y ronda, con la nota que le puso el modelo que NO lo vio
    (columnas COLUMNAS_INTERNAS; 'pliegue_interno' = la crisis del estudio que se dejó fuera; 'pieza' = su pieza de 5 min).
    """
    estudio = filas_entrenar(reparto, esquema=esquema)
    estudio = estudio.assign(pieza=estudio.id_tramo + '_' + estudio.desde_s.astype(str))
    partes = []
    grupos = list(estudio.groupby(['patient', 'ronda']))
    for (paciente, ronda), e in (grupos if progreso is None else progreso(grupos)):
        x = medidas[posicion.loc[e.id_clip].to_numpy()]
        y = (e.clase == clase_positiva).to_numpy(int)
        for k in sorted(e[e.clase == clase_positiva].pliegue.unique()):
            fuera = (e.pliegue == k).to_numpy()
            if y[~fuera].min() == y[~fuera].max():
                continue
            modelo = xgboost_arboles.crear(ajustes, semilla)
            modelo.fit(x[~fuera], y[~fuera], sample_weight=e.peso.to_numpy()[~fuera])
            d = e[fuera]
            partes.append(d.assign(esquema=esquema, pliegue_interno=int(k), t_s=tiempo_clip(d),
                                   nota=modelo.predict_proba(x[fuera])[:, 1])[COLUMNAS_INTERNAS])
    return pd.concat(partes, ignore_index=True) if partes else pd.DataFrame(columns=COLUMNAS_INTERNAS)
