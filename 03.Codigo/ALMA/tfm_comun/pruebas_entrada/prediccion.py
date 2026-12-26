"""
F03.00.CHB · La prueba de la entrada en la predicción (🧒 CHB-MIT): el camino de F03.02.CHB con cada receta.

Motivo para cambiar: que cambie cómo se examina una receta o cómo se decide si gana.

Para cada receta se hace EXACTAMENTE lo de la línea base (F03.02.CHB), sin cambiar nada más que las medidas:
    un XGBoost por ronda de cada niño (linea_base/por_ronda.py) ──► alarmas con el protocolo fijo (prediccion/alarmas.py)
    ──► prueba del azar y veredicto por niño (prediccion/azar_prediccion.py)
y después se compara cada receta con A niño a niño (la AUC de cada niño, con Wilcoxon) y en las alarmas.
"""

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from tfm_comun.pruebas_entrada.parametros import (ALFA, BAJADA_FA_PREDICCION, PERDIDA_SENSIBILIDAD_MAXIMA,
                                                         SUBIDA_AUC_PREDICCION)
from tfm_comun.linea_base.por_ronda import puntuar_rondas
from tfm_comun.prediccion.alarmas import resumen_ninos, resumen_rondas
from tfm_comun.prediccion.azar_prediccion import (auc_ninos, comparar_con_azar, prob_aviso_ventanas, techo_auc_azar,
                                                  veredicto_final)


def examinar(reparto, medidas, posicion, esquema):
    """El resultado por niño de unas medidas, como en F03.02.CHB §8: (tabla por niño, notas del examen)."""
    notas, _ = puntuar_rondas(reparto, medidas, posicion, esquema)
    por_ronda, _ = resumen_rondas(notas)
    t = comparar_con_azar(resumen_ninos(por_ronda), prob_aviso_ventanas(notas)[0]).join(auc_ninos(notas))
    t['techo_azar'] = techo_auc_azar(notas)[0]
    t['veredicto'] = veredicto_final(t)
    return t.droplevel('esquema'), notas


def cifras_globales(t):
    """Una fila con las cifras de una receta: niños 🟢, AUC mediana, crisis avisadas, falsas alarmas y tiempo en aviso."""
    return {'niños': len(t), 'niños 🟢': int(t.veredicto.str.startswith('🟢').sum()),
            'AUC mediana': float(t.auc.median()),
            'sensibilidad': float(t.avisadas.sum() / t.crisis.sum()),
            'FA/h': float(t.falsas_alarmas.sum() / t.horas_inter.sum()),
            'tiempo en aviso': float(t.horas_en_aviso.sum() / t.horas_inter.sum())}


def comparar_con_base(t, base, n_comparaciones):
    """Una receta frente a A, niño a niño: diferencia de AUC, Wilcoxon (con Bonferroni) y si gana según el listón.

    Gana si cumple UNO de los dos (parametros.py):
        1) la mediana de las diferencias de AUC ≥ SUBIDA_AUC_PREDICCION y p corregida < ALFA;
        2) FA/h global baja al menos BAJADA_FA_PREDICCION y la sensibilidad no cae más de PERDIDA_SENSIBILIDAD_MAXIMA.
    """
    ninos = t.index.intersection(base.index)
    dif = (t.auc.reindex(ninos) - base.auc.reindex(ninos)).dropna()
    p = float(wilcoxon(dif).pvalue) if (dif != 0).sum() >= 5 else np.nan
    p_corregida = min(1.0, p * n_comparaciones) if pd.notna(p) else np.nan
    g, gb = cifras_globales(t.loc[ninos]), cifras_globales(base.loc[ninos])
    sube_auc = dif.median() >= SUBIDA_AUC_PREDICCION and pd.notna(p_corregida) and p_corregida < ALFA
    baja_fa = (g['FA/h'] <= (1 - BAJADA_FA_PREDICCION) * gb['FA/h']
               and g['sensibilidad'] >= gb['sensibilidad'] - PERDIDA_SENSIBILIDAD_MAXIMA)
    return {'niños que suben': int((dif > 0).sum()), 'niños que bajan': int((dif < 0).sum()),
            'cambio mediano de AUC': float(dif.median()), 'p': p, 'p corregida': p_corregida,
            'cambio de FA/h': g['FA/h'] / gb['FA/h'] - 1 if gb['FA/h'] > 0 else np.nan,
            'cambio de sensibilidad': g['sensibilidad'] - gb['sensibilidad'],
            'sube la AUC': bool(sube_auc), 'baja las FA': bool(baja_fa), 'gana': bool(sube_auc or baja_fa)}
