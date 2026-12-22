"""
¿Predice mejor que el AZAR? Las dos comparaciones de la predicción por niño (🧒 CHB-MIT).

Motivo para cambiar: que cambie cómo se compara un modelo con el azar.

Imagen: fase_03_prediccion/chbmit/img/el_predictor_al_azar.png

1. Las ALARMAS frente a un "predictor al azar" (idea de Schelter et al., 2006; Snyder et al., 2008).
   En sencillo: si una alarma suena mucho, también "acierta" crisis por casualidad. La pregunta es: ¿con qué
   probabilidad sonaría ESTE modelo en 30 min cualesquiera de calma? Si suena igual de fácil en la calma que antes
   de una crisis, no predice nada.
       - Probabilidad de avisar por casualidad (prob_aviso_ventanas(), la que se usa): se recorre el 💤 del examen
         del propio modelo en ventanas de 30 min (el SOP), cada una empezando "en frío" (sin alarma previa, igual que
         cada ⏳, que está a horas de cualquier otra alarma), y se cuenta en qué parte suena al menos una alarma.
       - La fórmula clásica p = 1 - exp(-FA/h · SOP) (prob_aviso_azar()) supone alarmas repartidas al azar. Se
         queda corta cuando el modelo pita casi siempre: el periodo refractario le pone tope a las FA/h (como mucho
         2 por hora) y la fórmula cree que avisa poco. Se guarda solo como referencia (F03.02.CHB, 2026-11-30).
       - Con n crisis, ¿qué probabilidad hay de avisar al menos las k que avisó el modelo por pura casualidad?
             suma, de j = k a n, de C(n, j) · p^j · (1 - p)^(n - j)       (binomial: p_valor())
       - Veredicto (veredicto_final()): 🟢 solo si esa probabilidad es menor que ALFA (5 %) Y la AUC del niño
         supera su techo del azar (punto 2). Así no sale 🟢 un modelo que acierta solo porque pita siempre.
   Ojo: con 20 niños, por pura casualidad ~1 (20 × 5 %) podría salir "mejor que el azar". Se dice en el notebook.

2. La NOTA (AUC) frente al techo del azar, como en F02.04.CHB: a cada pieza de 5 min del examen se le da un número
   al azar, se calcula su AUC y se repite muchas veces. El techo es el percentil 95: solo 1 de cada 20 veces el azar
   llega ahí. Se sortea por piezas (no por clips) porque los clips seguidos se parecen: así el azar baila lo que
   bailaría de verdad.
"""

from math import comb, exp

import numpy as np
import pandas as pd

from tfm_comun.prediccion.chuleta import PERCENTIL_AZAR, SEMILLA_AZAR, VECES_AZAR, auc
from tfm_comun.prediccion.alarmas import alarmas, suavizar_causal
from tfm_comun.prediccion.emparejado_hora import PIEZA_S
from tfm_comun.prediccion.umbrales_chbmit import SOP_S, SUAVIZADO_CAUSAL_S, UMBRAL_ALARMA

ALFA = 0.05     # nivel de la prueba: "mejor que el azar" si la casualidad lo explica menos de 1 de cada 20 veces


COBERTURA_VENTANA = 0.9   # una ventana de calma cuenta si tiene grabado al menos el 90 % de sus 30 min


def prob_aviso_azar(fa_por_hora, sop_s=SOP_S):
    """REFERENCIA (fórmula clásica): probabilidad de que alarmas repartidas al azar, fa_por_hora por hora, caigan en
    un SOP. Se queda corta si el modelo pita casi siempre (el refractario limita las FA/h): usar prob_aviso_ventanas()."""
    return 1 - exp(-float(fa_por_hora) * sop_s / 3600)


def p_valor(avisadas, crisis, p):
    """Probabilidad de avisar AL MENOS `avisadas` de `crisis` por pura casualidad (binomial con probabilidad p)."""
    if avisadas <= 0:
        return 1.0
    return float(sum(comb(crisis, j) * p ** j * (1 - p) ** (crisis - j) for j in range(int(avisadas), int(crisis) + 1)))


def ventanas_calma(notas, clase_positiva='preictal', sop_s=SOP_S, umbral=UMBRAL_ALARMA, suavizado_s=SUAVIZADO_CAUSAL_S,
                   umbral_por_ronda=None, cobertura=COBERTURA_VENTANA):
    """Las ventanas de calma de 30 min de cada ronda y en cuántas suena el modelo (en frío).

    Qué hace, para cada ronda:
        1. Coge sus clips de 💤 del examen, tramo a tramo y en orden de tiempo.
        2. Desde cada clip, abre una ventana de sop_s (30 min) y aplica el protocolo de alarma EN FRÍO (sin alarma
           previa): suavizado causal (con el pasado del tramo), umbral y refractario (alarmas.py). Las ventanas con
           menos de `cobertura` de señal grabada (final de un tramo) no cuentan.
    Devuelve: DataFrame con una fila por ronda: esquema, patient, ronda, suenan, ventanas.
    umbral_por_ronda: opcional, {(esquema, niño, ronda): umbral}.
    """
    filas = []
    calma = notas[notas.clase != clase_positiva]
    for (esquema, paciente, ronda), g in calma.groupby(['esquema', 'patient', 'ronda']):
        u = umbral if umbral_por_ronda is None else umbral_por_ronda[(esquema, paciente, ronda)]
        suenan = total = 0
        for _, d in g.groupby('id_tramo'):
            d = d.assign(fin_s=d.t_s + d.segundos).sort_values('fin_s')
            fin, inicio, seg = d.fin_s.to_numpy(), d.t_s.to_numpy(), d.segundos.to_numpy()
            nota = suavizar_causal(fin, d.nota.to_numpy(), suavizado_s)
            for i in range(len(fin)):
                dentro = (fin > inicio[i]) & (fin <= inicio[i] + sop_s)
                if seg[dentro].sum() < cobertura * sop_s:
                    continue
                total += 1
                suenan += bool(alarmas(fin[dentro], nota[dentro], u).any())
        filas.append({'esquema': esquema, 'patient': paciente, 'ronda': ronda, 'suenan': suenan, 'ventanas': total})
    return pd.DataFrame(filas)


def prob_aviso_ventanas(notas, clase_positiva='preictal', sop_s=SOP_S, umbral=UMBRAL_ALARMA,
                        suavizado_s=SUAVIZADO_CAUSAL_S, umbral_por_ronda=None, cobertura=COBERTURA_VENTANA):
    """Probabilidad de que el modelo avise "por casualidad": en qué parte de sus ventanas de calma de 30 min suena.

    Junta las rondas de cada niño (ventanas_calma()): p = ventanas en las que suena al menos una alarma / ventanas.
    Es lo que haría el modelo en 30 min de calma cualesquiera: la vara de medir justa para sus avisos en el ⏳.

    Devuelve: Serie {(esquema, niño): p} y Serie {(esquema, niño): ventanas que cuentan}.
    """
    v = ventanas_calma(notas, clase_positiva, sop_s, umbral, suavizado_s, umbral_por_ronda, cobertura)
    g = v.groupby(['esquema', 'patient'])[['suenan', 'ventanas']].sum()
    return (g.suenan / g.ventanas.where(g.ventanas > 0)), g.ventanas


def comparar_con_azar(ninos, p_aviso, sop_s=SOP_S):
    """Añade a la tabla de niños (alarmas.resumen_ninos()) la prueba del predictor al azar.

    p_aviso: Serie {(esquema, niño): probabilidad de avisar por casualidad} de prob_aviso_ventanas().
    Columnas nuevas: p_azar (la que se usa), p_azar_formula (la clásica, solo referencia), avisadas_azar (las que
    avisaría de media por casualidad) y p_valor (binomial).
    """
    t = ninos.copy()
    t['p_azar'] = p_aviso.reindex(t.index)
    t['p_azar_formula'] = [prob_aviso_azar(f, sop_s) for f in t.fa_por_hora]
    t['avisadas_azar'] = t.p_azar * t.crisis
    t['p_valor'] = [p_valor(k, n, p) if pd.notna(p) else np.nan for k, n, p in zip(t.avisadas, t.crisis, t.p_azar)]
    return t


def veredicto_final(t, alfa=ALFA):
    """🟢 mejor que el azar: la binomial da p < alfa Y la AUC supera su techo del azar. Si no, 🔴 como el azar.

    t: tabla con 'avisadas', 'p_valor', 'auc' y 'techo_azar' (comparar_con_azar() + auc_ninos() + techo_auc_azar()).
    """
    bien = (t.avisadas > 0) & (t.p_valor < alfa) & (t.auc > t.techo_azar)
    return pd.Series(np.where(bien, '🟢 mejor que el azar', '🔴 como el azar'), index=t.index)


def auc_ninos(notas, clase_positiva='preictal'):
    """AUC de cada niño con todos los clips de examen de sus rondas, y la mediana de la AUC de cada ronda."""
    filas = []
    for (esquema, paciente), g in notas.groupby(['esquema', 'patient']):
        por_ronda = g.groupby('ronda').apply(lambda r: auc(r.nota, r.clase == clase_positiva), include_groups=False)
        filas.append({'esquema': esquema, 'patient': paciente, 'auc': auc(g.nota, g.clase == clase_positiva),
                      'auc_mediana_rondas': float(np.nanmedian(por_ronda)) if por_ronda.notna().any() else np.nan})
    return pd.DataFrame(filas).set_index(['esquema', 'patient'])


def techo_auc_azar(notas, clase_positiva='preictal', veces=VECES_AZAR, percentil=PERCENTIL_AZAR,
                   semilla=SEMILLA_AZAR, pieza_s=PIEZA_S):
    """Techo del azar de la AUC de cada niño: un número al azar por pieza de 5 min, repetido `veces` veces.

    Devuelve:
        (techo, repeticiones): Serie {(esquema, niño): percentil de las AUC al azar} y la tabla de repeticiones
        (filas = repeticiones, columnas = niños) para dibujar la banda del azar.
    """
    generador = np.random.default_rng(semilla)
    columnas = {}
    for clave, g in notas.groupby(['esquema', 'patient']):
        pieza = pd.factorize(g.id_tramo.astype(str) + '_' + (g.clip_desde_s // pieza_s).astype(int).astype(str))[0]
        es_pre = (g.clase == clase_positiva).to_numpy()
        columnas[clave] = [auc(generador.random(pieza.max() + 1)[pieza], es_pre) for _ in range(veces)]
    repeticiones = pd.DataFrame(columnas)
    repeticiones.columns = pd.MultiIndex.from_tuples(list(columnas), names=['esquema', 'patient'])
    return repeticiones.quantile(percentil / 100), repeticiones
