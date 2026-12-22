"""
De la nota del modelo a las ALARMAS, y cómo se cuentan: crisis avisadas, falsas alarmas por hora y tiempo en aviso.

Motivo para cambiar: que cambie el protocolo de alarma o cómo se cuentan sus aciertos y fallos.

Imagen: fase_03_prediccion/chbmit/img/de_nota_a_alarma.png

El protocolo está fijado ANTES de ver resultados en umbrales_chbmit.py (SUAVIZADO_CAUSAL_S, UMBRAL_ALARMA,
REFRACTARIO_S), como piden Gao 2022 y Desta 2026. En sencillo, como la alarma de humo de una cocina:
    1. Cada clip (60 s) recibe una nota de 0 a 1. Se decide al ACABAR el clip (no se puede usar el futuro).
    2. Suavizado causal: la nota de un momento es la media de las del último SUAVIZADO_CAUSAL_S (solo pasado).
       Con clips de 60 s y 60 s de suavizado, es la nota del propio clip.
    3. Si la nota llega a UMBRAL_ALARMA, suena la alarma... salvo que ya hubiera sonado hace menos de
       REFRACTARIO_S (30 min): una alarma "dura" el SOP, no se repite cada minuto.
    4. La alarma dice "en los próximos 30 min (SOP), después de al menos 5 min (SPH), llega una crisis".
Cómo se cuenta (en el EXAMEN de cada ronda: el ⏳ de una crisis y su bloque de 💤):
    - Crisis AVISADA: alguna alarma sonó dentro de su ⏳ preictal (justo el hueco en que el aviso es correcto).
    - FALSA ALARMA: una alarma que suena en el 💤 interictal. Se cuentan por hora de 💤 (FA/h).
    - TIEMPO EN AVISO: qué parte del 💤 se pasa con la alarma puesta (sonando o dentro de sus 30 min).
      Importa porque un modelo que avisa siempre acierta todas las crisis, pero vive en alarma: no sirve.
"""

import numpy as np
import pandas as pd

from tfm_comun.prediccion.umbrales_chbmit import REFRACTARIO_S, SPH_S, SUAVIZADO_CAUSAL_S, UMBRAL_ALARMA


def suavizar_causal(fin_s, nota, ventana_s=SUAVIZADO_CAUSAL_S):
    """Media de las notas cuyo clip acabó en los últimos ventana_s segundos (solo pasado). fin_s ordenado."""
    fin_s, nota = np.asarray(fin_s, dtype=float), np.asarray(nota, dtype=float)
    acumulada = np.concatenate([[0.0], np.cumsum(nota)])
    desde = np.searchsorted(fin_s, fin_s - ventana_s, side='right')     # primer clip dentro de la ventana
    hasta = np.arange(len(fin_s)) + 1
    return (acumulada[hasta] - acumulada[desde]) / np.maximum(hasta - desde, 1)


def alarmas(fin_s, nota, umbral=UMBRAL_ALARMA, refractario_s=REFRACTARIO_S):
    """True en los clips en los que SUENA una alarma (nota ≥ umbral y sin otra alarma en los últimos refractario_s)."""
    suena = np.zeros(len(fin_s), dtype=bool)
    ultima = -np.inf
    for i, (t, n) in enumerate(zip(fin_s, nota)):
        if n >= umbral and t >= ultima + refractario_s:
            suena[i], ultima = True, t
    return suena


def en_aviso(fin_s, suena, duracion_s=REFRACTARIO_S):
    """True en los clips que acaban con la alarma puesta: sonó en ese clip o hace menos de duracion_s."""
    fin_s = np.asarray(fin_s, dtype=float)
    momentos = fin_s[np.asarray(suena)]
    if not len(momentos):
        return np.zeros(len(fin_s), dtype=bool)
    k = np.searchsorted(momentos, fin_s, side='right') - 1           # última alarma anterior o en ese clip
    return (k >= 0) & (fin_s - momentos[np.maximum(k, 0)] < duracion_s)


def alarmas_ronda(notas_ronda, clase_positiva='preictal', umbral=UMBRAL_ALARMA, suavizado_s=SUAVIZADO_CAUSAL_S):
    """Aplica el protocolo a una ronda: devuelve sus clips ordenados en el tiempo con 'nota_suave', 'suena', 'en_aviso'.

    suavizado_s y umbral: los del protocolo principal por defecto; las otras formas de alarmar (F03.03.CHB,
    formas_alarma.py) pasan los suyos.
    """
    r = notas_ronda.assign(fin_s=notas_ronda.t_s + notas_ronda.segundos).sort_values('fin_s').reset_index(drop=True)
    r['nota_suave'] = suavizar_causal(r.fin_s, r.nota, suavizado_s)
    r['suena'] = alarmas(r.fin_s.to_numpy(), r.nota_suave.to_numpy(), umbral)
    r['en_aviso'] = en_aviso(r.fin_s, r.suena)
    return r


def resumen_ronda(r, clase_positiva='preictal'):
    """Lo que pasó en una ronda (salida de alarmas_ronda()): ¿se avisó la crisis?, falsas alarmas, horas y aviso."""
    pre, inter = r[r.clase == clase_positiva], r[r.clase != clase_positiva]
    avisos = pre[pre.suena]
    inicio_crisis = pre.t_fin_tramo_s.max() + SPH_S if len(pre) else np.nan   # el ⏳ acaba SPH antes de la crisis
    return {
        'clips_pre': len(pre), 'clips_inter': len(inter),
        'avisada': bool(len(avisos)),
        'antelacion_min': (inicio_crisis - avisos.fin_s.min()) / 60 if len(avisos) else np.nan,
        'falsas_alarmas': int(inter.suena.sum()),
        'horas_inter': inter.segundos.sum() / 3600,
        'horas_en_aviso': inter.segundos[inter.en_aviso].sum() / 3600,
    }


def resumen_rondas(notas, clase_positiva='preictal', umbral=UMBRAL_ALARMA, suavizado_s=SUAVIZADO_CAUSAL_S,
                   umbral_por_ronda=None):
    """Aplica el protocolo a todas las rondas: (resumen por ronda, clips con sus alarmas).

    umbral_por_ronda: opcional, {(esquema, niño, ronda): umbral} cuando cada ronda tiene el suyo (formas_alarma.py).
    """
    filas, clips = [], []
    for (esquema, paciente, ronda), g in notas.groupby(['esquema', 'patient', 'ronda'], sort=True):
        u = umbral if umbral_por_ronda is None else umbral_por_ronda[(esquema, paciente, ronda)]
        r = alarmas_ronda(g, clase_positiva, u, suavizado_s)
        clips.append(r)
        filas.append({'esquema': esquema, 'patient': paciente, 'ronda': ronda, 'crisis_id': g.crisis_id.dropna().iloc[0]
                      if g.crisis_id.notna().any() else None, **resumen_ronda(r, clase_positiva)})
    return pd.DataFrame(filas), pd.concat(clips, ignore_index=True)


def resumen_ninos(por_ronda):
    """Junta las rondas de cada niño: crisis, avisadas, sensibilidad, falsas alarmas por hora y tiempo en aviso."""
    g = por_ronda.groupby(['esquema', 'patient'])
    t = pd.DataFrame({
        'crisis': g.size(),
        'avisadas': g.avisada.sum().astype(int),
        'falsas_alarmas': g.falsas_alarmas.sum(),
        'horas_inter': g.horas_inter.sum(),
        'horas_en_aviso': g.horas_en_aviso.sum(),
        'antelacion_min': g.antelacion_min.median(),
    })
    t['sensibilidad'] = t.avisadas / t.crisis
    t['fa_por_hora'] = t.falsas_alarmas / t.horas_inter
    t['tiempo_en_aviso'] = t.horas_en_aviso / t.horas_inter
    return t
