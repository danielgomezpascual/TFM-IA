"""
De la nota a la alarma, de dos formas, con la prueba del azar de cada una.

Motivo para cambiar: que cambie cuándo suena la alarma.

    hoy      suena en cuanto un minuto llega a 0,5
    insiste  suena si 4 de los últimos 5 minutos llegan a 0,5. Como un detector de humo que no salta con una tostada
En las dos, después de sonar hay 30 min de silencio. La prueba del azar mira cuántas veces suena ESA MISMA alarma en 30 min de calma cualesquiera.
"""

import numpy as np

from tfm_comun.prediccion.alarmas import resumen_ninos, resumen_rondas
from tfm_comun.prediccion.azar_prediccion import comparar_con_azar, prob_aviso_ventanas
from tfm_comun.prediccion.cierre.conjunta import prueba_conjunta
from tfm_comun.prediccion.gru_mejor import parametros as P
from tfm_comun.prediccion.umbrales_chbmit import UMBRAL_ALARMA


def insistir(notas):
    """Las notas cambiadas por la parte de los últimos INSISTE_MINUTOS que llega a UMBRAL_ALARMA (solo pasado, dentro de cada crisis)."""
    salida = notas.reset_index(drop=True).copy()
    valor = np.empty(len(salida))
    fin, pasa = (salida.t_s + salida.segundos).to_numpy(float), (salida.nota >= UMBRAL_ALARMA).to_numpy()
    for filas in salida.groupby(['patient', 'ronda']).indices.values():
        o = filas[np.argsort(fin[filas], kind='stable')]
        suma = np.r_[0, np.cumsum(pasa[o])]
        desde = np.searchsorted(fin[o], fin[o] - 60 * P.INSISTE_MINUTOS + 1e-3, side='right')
        valor[o] = (suma[1:] - suma[desde]) / P.INSISTE_MINUTOS
    return salida.assign(nota=valor)


def tabla(notas, regla):
    """Por niño: crisis, avisadas, falsas alarmas, horas y la probabilidad de avisar por casualidad con esa regla."""
    n, umbral = (notas, UMBRAL_ALARMA) if regla == 'hoy' else (insistir(notas), P.INSISTE_POSITIVOS / P.INSISTE_MINUTOS - 1e-6)
    por_ronda, _ = resumen_rondas(n, umbral=umbral)
    return comparar_con_azar(resumen_ninos(por_ronda), prob_aviso_ventanas(n, umbral=umbral)[0]).droplevel('esquema')


def cifras(notas, regla):
    """Las cifras de todos los niños juntos con una regla."""
    t = tabla(notas, regla)
    j = prueba_conjunta(t)
    return {'crisis': j['crisis'], 'avisadas': j['avisadas'], 'avisaría el azar': j['avisaría el azar'], 'p conjunta': j['p conjunta'],
            'FA/h': t.falsas_alarmas.sum() / t.horas_inter.sum(), 'tiempo en aviso': t.horas_en_aviso.sum() / t.horas_inter.sum()}
