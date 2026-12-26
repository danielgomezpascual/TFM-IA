"""
La AUC por persona, las alarmas con las mismas falsas alarmas y el semáforo.

Motivo para cambiar: que cambie cómo se resume o se compara un modelo.

chb01 y chb21 son la misma niña: cuentan como una persona al hacer medias, al comparar y al elegir listones.
"""

import numpy as np
import pandas as pd

from tfm_comun.prediccion.alarmas import resumen_rondas, suavizar_causal
from tfm_comun.prediccion.cierre_justo.listones import cifras, por_nino
from tfm_comun.prediccion.contexto_largo.juzgar import auc_por_ronda
from tfm_comun.prediccion.cortafuegos import parametros as P
from tfm_comun.prediccion.supervisor.aprender import persona
from tfm_comun.prediccion.supervisor.comparar import Contador


def auc_por_persona(notas, rondas=None):
    """La AUC de cada crisis, y la media de cada persona. rondas: opcional, un índice (patient, ronda) para quedarse solo con esas crisis."""
    a = auc_por_ronda(notas)
    a = a if rondas is None else a[a.index.isin(rondas)]
    quien = persona(pd.Series(a.index.get_level_values(0), index=a.index))
    return a.groupby(quien.to_numpy()).mean().rename_axis('persona')


def falsas_con_cada_liston(notas, contador):
    """Falsas alarmas de cada niño (columnas) con cada listón (filas)."""
    return pd.DataFrame({u: contador.falsas(notas.nota, u) for u in P.LISTONES}).T


def alarmas_a_igual_fa(notas, objetivo):
    """Las alarmas de un modelo cuando se le piden `objetivo` falsas alarmas por hora. El listón de cada niño se elige con las DEMÁS personas.

    Devuelve (cifras de todos juntos, crisis avisadas: Serie de bool por (patient, ronda), listones).
    """
    contador = Contador(notas)
    falsas, horas = falsas_con_cada_liston(notas, contador), contador.horas
    quien = persona(pd.Series(horas.index, index=horas.index))
    listones = {}
    for nino in horas.index:
        otros = horas.index[quien != quien[nino]]
        fa = falsas[otros].sum(axis=1) / horas[otros].sum()
        listones[nino] = min(fa.index[fa <= objetivo], default=P.LISTONES[-1])
    listones = pd.Series(listones, name='listón')
    llega = notas.assign(nota=(notas.nota >= notas.patient.map(listones)).astype(float))      # 1 si llega a su listón: así se cuentan todas igual
    ronda, _ = resumen_rondas(llega, umbral=0.5)
    return cifras(por_nino(llega, 0.5)), ronda.set_index(['patient', 'ronda']).avisada.astype(bool), listones


def semaforo(notas):
    """De qué color estaría el semáforo antes de cada crisis: la nota media de su ⏳, frente a las medias de 30 min de su calma del examen."""
    lugar = {}
    for clave, g in notas.groupby(['patient', 'ronda']):
        c = g[g.clase != 'preictal'].assign(fin_s=lambda d: d.t_s + d.segundos).sort_values('fin_s')
        medias = np.sort(np.round(suavizar_causal(c.fin_s, c.nota.astype(float), P.MEDIA_SEMAFORO_S), 4))
        suya = np.round(g.nota[g.clase == 'preictal'].astype(float).mean(), 4)
        lugar[clave] = (np.searchsorted(medias, suya, 'left') + np.searchsorted(medias, suya, 'right')) / 2 / len(medias)      # empates: medio
    s = pd.Series(lugar)
    return {'🔴 rojo': int((s >= P.ROJO).sum()), '🟠 ámbar': int(((s >= P.VERDE) & (s < P.ROJO)).sum()), '🟢 verde': int((s < P.VERDE).sum()), 'crisis': len(s)}
