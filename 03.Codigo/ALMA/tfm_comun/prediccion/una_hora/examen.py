"""
Los exámenes con cada distancia, y cuánto suena la alarma cerca de una crisis.

Motivo para cambiar: que cambie qué exámenes se hacen o cómo se mira la calma cercana.

El examen es el justo de F03.17.CHB, con calma a los dos lados, como en F03.18.CHB. Lo único que cambia es la distancia mínima a una crisis, y se
pide LO MISMO a la calma y a las crisis: si no, "hace poco hubo una crisis" volvería a delatar la respuesta.
"""

import numpy as np
import pandas as pd

from tfm_comun.prediccion.cierre.limpias import rondas_limpias, solo_rondas
from tfm_comun.prediccion.justo import parametros as PJ
from tfm_comun.prediccion.justo.examen import reparto_vecino

CERCANIA = ['1-2 h después de una crisis', '1-2 h antes de una crisis', 'de 2 a 4 h', 'más de 4 h']


def examen_a(minutos, horas):
    """El examen con todo a `horas` o más de una crisis. minutos: ⏳ y calma juntos. Devuelve (reparto, tabla de rondas)."""
    calma = minutos.clase == 'interictal'
    m = minutos[~calma | (minutos[['horas_anterior', 'horas_siguiente']].min(axis=1) >= horas)].copy()
    m['horas_desde_crisis'] = m.horas_anterior
    m['segundos_entreno'] = m.segundos_validos
    reparto, rondas = reparto_vecino(m, rondas_limpias(m, horas))
    rondas['dos_lados'] = rondas.entra & (rondas.antes >= PJ.MIN_LADO) & (rondas.despues >= PJ.MIN_LADO)
    return solo_rondas(reparto, rondas.index[rondas.dos_lados]).reset_index(drop=True), rondas


def cercania(minutos):
    """A cuánto está cada minuto de calma de la crisis más próxima, y de qué lado."""
    ant, sig = minutos.horas_anterior.to_numpy(), minutos.horas_siguiente.to_numpy()
    cerca = np.minimum(ant, sig)
    return np.select([(cerca < 2) & (ant <= sig), cerca < 2, cerca < 4], CERCANIA[:3], CERCANIA[3])


def suena_segun_cercania(notas, minutos, listones):
    """Parte de los minutos de calma del examen que llegan al listón, según lo cerca que esté una crisis (media de los niños que tienen ese grupo)."""
    grupo = pd.Series(cercania(minutos), index=minutos.id_clip)
    filas = {}
    for m, n in notas.items():
        c = n[n.clase == 'interictal'].drop_duplicates(['patient', 'ronda', 'id_clip'])
        parte = (c.nota >= listones[m]).groupby([c.patient, c.id_clip.map(grupo)]).mean()
        filas[m] = parte.groupby(level=1).mean().reindex(CERCANIA)
    t = pd.DataFrame(filas)
    c = next(iter(notas.values()))
    c = c[c.clase == 'interictal'].drop_duplicates('id_clip')
    return t.assign(minutos=c.id_clip.map(grupo).value_counts().reindex(CERCANIA), ninos=c.patient.groupby(c.id_clip.map(grupo)).nunique().reindex(CERCANIA))
