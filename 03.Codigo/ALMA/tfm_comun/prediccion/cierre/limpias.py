"""
Las crisis limpias: las que no tienen otra poco antes.

Motivo para cambiar: que cambie cuándo una crisis se considera limpia.

La calma se eligió a 2 h o más de cualquier crisis. A las crisis solo se les pedían 35 min. Así, "hace poco hubo una crisis" delataba el ⏳.
Aquí se pide lo mismo a las dos: 2 h sin crisis antes de que empiece el ⏳.
"""

import pandas as pd

from tfm_comun.prediccion.cierre import parametros as P


def rondas_limpias(examen, limpia_h=P.LIMPIA_H):
    """Serie de bool con índice (patient, ronda): True si la crisis del examen es limpia. examen: con 'horas_desde_crisis'."""
    pre = examen[examen.clase == 'preictal']
    return pre.groupby(['patient', 'ronda']).horas_desde_crisis.min() >= limpia_h


def solo_rondas(tabla, rondas):
    """Las filas de unas rondas. rondas: Serie de bool con índice (patient, ronda), o un índice de rondas."""
    indice = rondas.index[rondas.to_numpy(bool)] if isinstance(rondas, pd.Series) else rondas
    return tabla[pd.MultiIndex.from_frame(tabla[['patient', 'ronda']]).isin(indice)]


def estudio_limpio(reparto, limpia_h=P.LIMPIA_H):
    """El reparto sin los ⏳ de estudio de las crisis con otra cerca. Los pesos vuelven a igualar las dos clases en cada ronda."""
    r = reparto.copy()
    pre = r.clase.eq('preictal')
    sucias = r[pre].groupby('crisis_id').horas_desde_crisis.min()
    estudia = r.entrenar & (r.peso_entreno > 0)
    quitar = pre & estudia & r.crisis_id.isin(sucias.index[sucias < limpia_h])
    r.loc[quitar, 'entrenar'] = False
    r.loc[quitar, 'peso_entreno'] = 0.0
    queda = pre & estudia & ~quitar
    clave = [r.patient, r.ronda]
    antes = r.peso_entreno.where(estudia & ~pre, 0).groupby(clave).transform('sum')     # lo que pesa la calma
    ahora = r.peso_entreno.where(queda, 0).groupby(clave).transform('sum')
    r.loc[queda, 'peso_entreno'] = (r.peso_entreno * antes / ahora)[queda]
    return r
