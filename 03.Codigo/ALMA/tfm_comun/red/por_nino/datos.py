"""
Qué clips usa la red general de 🧒 CHB-MIT para aprender, para validar y para poner nota (F03.04.CHB).

Motivo para cambiar: que cambie qué clips entran en la red general o cuánto pesa cada uno.

Imagen: fase_03_prediccion/chbmit/img/una_red_por_nino.png

PARA APRENDER (clips_aprender):
    De cada niño se cogen los clips de su ESTUDIO (F02.06.CHB: entrenar y peso > 0), juntando todas sus rondas y
    cada clip una sola vez. Es su ⏳ preictal y el 💤 interictal emparejado por hora del día (F02.03.CHB): así la red
    tampoco puede aprender "noche = crisis" (el atajo del sueño de F02.04.CHB).
    - Pesos: cada niño pesa lo MISMO en total, y dentro de cada niño ⏳ y 💤 pesan lo mismo. Si no, los niños con
      muchas crisis (chb15, chb12...) mandarían en la red y aprendería "su" forma de avisar.
    - Validación: de cada niño se aparta su última crisis (su pliegue: ⏳ y 💤). La red no aprende con ella; solo
      sirve para elegir la mejor época (parada temprana).

PARA PONER NOTA (filas_nino): del niño del examen, el EXAMEN de cada ronda (con él se mide todo, como en
F03.02.CHB) y su ESTUDIO de cada ronda (con él se hacen las minirrondas para elegir la forma de alarmar, F03.03.CHB).
La red general no ha visto a este niño, así que todas sus notas son "en frío".
"""

import numpy as np
import pandas as pd

from tfm_comun.red.clips.reparto_final import filas_entrenar, filas_examinar
from tfm_comun.red.por_nino.parametros import CRISIS_VALIDACION_POR_NINO


def clips_aprender(reparto, esquema, clase_positiva='preictal', crisis_validacion=CRISIS_VALIDACION_POR_NINO):
    """Los clips de estudio de todos los niños, cada uno una vez, con su papel ('aprende' o 'valida') y su peso.

    Devuelve un DataFrame (una fila por clip) con las columnas del reparto, 'papel_general', 'peso' (los pesos de
    arriba, dentro de cada papel) y 'segundos' (los de entrenar, F02.06.CHB).
    """
    estudio = filas_entrenar(reparto, esquema=esquema).drop_duplicates('id_clip').reset_index(drop=True)
    # 1) Validación: la(s) última(s) crisis de cada niño (por su pliegue, que es el orden en el tiempo)
    validacion = {}
    for nino, d in estudio.groupby('patient'):
        pliegues = sorted(d.loc[d.clase == clase_positiva, 'pliegue'].unique())
        validacion[nino] = set(pliegues[-crisis_validacion:]) if len(pliegues) > crisis_validacion else set()
    estudio['papel_general'] = np.where([p in validacion[n] for n, p in zip(estudio.patient, estudio.pliegue)],
                                        'valida', 'aprende')
    # 2) Pesos: cada niño lo mismo y, dentro, ⏳ y 💤 lo mismo (en cada papel)
    cuantos = estudio.groupby(['papel_general', 'patient', 'clase']).id_clip.transform('size')
    estudio['peso'] = 0.5 / cuantos
    estudio['peso'] = estudio.peso / estudio.groupby('papel_general').peso.transform('mean')   # media 1 en cada papel
    return estudio


def resumen_aprender(aprender, clase_positiva='preictal'):
    """Por niño y papel: clips ⏳ y 💤 y crisis (pliegues con ⏳). Para enseñarlo en una tabla."""
    g = aprender.assign(es_pre=aprender.clase == clase_positiva).groupby(['patient', 'papel_general'])
    t = pd.DataFrame({'clips_pre': g.es_pre.sum(), 'clips_inter': g.size() - g.es_pre.sum(),
                      'crisis': g.apply(lambda d: d.loc[d.clase == clase_positiva, 'pliegue'].nunique(), include_groups=False)})
    return t.unstack('papel_general').fillna(0).astype(int)


def filas_nino(reparto, esquema, nino):
    """El examen y el estudio de todas las rondas de un niño: (examen, estudio), cada uno con su 'peso' y 'segundos'."""
    examen = filas_examinar(reparto, esquema=esquema, patient=nino, papel='examen').reset_index(drop=True)
    estudio = filas_entrenar(reparto, esquema=esquema, patient=nino).reset_index(drop=True)
    return examen, estudio
