"""
DIRECCIÓN POR NIÑO (F03.10.CHB): dar la vuelta a las notas de una ronda si en su ESTUDIO salen al revés.

Motivo para cambiar: que cambie la regla o su umbral (siempre ANTES de mirar el examen).

Imagen: fase_03_prediccion/chbmit/img/direccion_por_nino.png

La regla, fijada antes de mirar:
    en cada ronda, AUC de las notas de prueba del estudio (internas: minirrondas, o las notas de la red general
    sobre el estudio) · si es < UMBRAL_VUELTA (0,5)  ->  nota nueva = 1 - nota, en el examen Y en las internas.

Por qué puede tener sentido: la GRU general (F03.04.CHB) aprendió de OTROS niños. En algunos niños el patrón sale
al revés (la nota baja antes de la crisis), y eso ya se ve en su estudio. Sin crisis suficientes no se decide:
con menos de MIN_CRISIS_VUELTA crisis en el estudio, la ronda se deja como está.

Se da la vuelta también a las internas para que la forma de alarmar se elija con notas en la misma dirección
que las del examen.
"""

import numpy as np
import pandas as pd

from tfm_comun.prediccion.chuleta import auc

UMBRAL_VUELTA = 0.5
MIN_CRISIS_VUELTA = 2
CLAVE_RONDA = ['esquema', 'patient', 'ronda']


def direccion_rondas(internas, clase_positiva='preictal', umbral=UMBRAL_VUELTA, min_crisis=MIN_CRISIS_VUELTA):
    """Una fila por ronda: crisis del estudio, AUC del estudio y si se da la vuelta (solo con el estudio)."""
    filas = []
    for clave, d in internas.groupby(CLAVE_RONDA):
        positivos = d[d.clase == clase_positiva]
        crisis = positivos.id_tramo.nunique()
        a = auc(d.nota, d.clase == clase_positiva)
        vuelta = bool(crisis >= min_crisis and not np.isnan(a) and a < umbral)
        filas.append(dict(zip(CLAVE_RONDA, clave), crisis_estudio=crisis, auc_estudio=a, vuelta=vuelta))
    return pd.DataFrame(filas)


def aplicar_direccion(notas, internas, decision):
    """Copias de notas e internas con 1 - nota en las rondas marcadas con vuelta=True."""
    marcadas = decision.loc[decision.vuelta, CLAVE_RONDA]

    def girar(d):
        d = d.copy()
        m = d.set_index(CLAVE_RONDA).index.isin(pd.MultiIndex.from_frame(marcadas))
        d.loc[m, 'nota'] = 1 - d.loc[m, 'nota']
        return d
    return girar(notas), girar(internas)
