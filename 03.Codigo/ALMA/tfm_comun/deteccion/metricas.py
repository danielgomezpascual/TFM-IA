"""
Las cifras de un examen de detección: AUC (con intervalo), sensibilidad, especificidad, crisis detectadas y falsas
alarmas por hora.

Motivo para cambiar: que cambie cómo se mide la detección.

En sencillo, con un examen de clips de 12 s, cada uno con su nota (0-1):
    AUC                 probabilidad de que un clip ⚡ al azar tenga más nota que un clip 💤 al azar
                        (0,5 = moneda al aire; 1 = perfecto). No depende del umbral.
    sensibilidad (clip) qué parte de los clips ⚡ pasan del umbral.
    especificidad       qué parte de los clips 💤 se quedan por debajo del umbral.
    crisis detectadas   qué parte de las CRISIS tienen al menos un clip por encima del umbral. Es lo que le importa
                        al paciente: que se avise de la crisis, aunque no se marque cada segundo.
    falsas alarmas/h    cuántas veces "salta" el detector en el 💤 por hora. Varios clips seguidos por encima del
                        umbral cuentan como UNA alarma (como un pitido largo).
"""

import numpy as np
import pandas as pd

from tfm_comun.deteccion.parametros import (CLIP_S, HORA_S, NIVEL_INTERVALO, SEMILLA_DETECCION, UMBRAL_DETECCION,
                                            VECES_INTERVALO)


def auc(nota, y):
    """AUC por rangos (Mann-Whitney), sin librerías extra. NaN si falta alguna de las dos clases."""
    nota, y = np.asarray(nota, dtype=float), np.asarray(y).astype(bool)
    n_pos, n_neg = y.sum(), (~y).sum()
    if n_pos == 0 or n_neg == 0:
        return np.nan
    rangos = pd.Series(nota).rank(method='average').to_numpy()
    return float((rangos[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def intervalo_auc(notas, veces=VECES_INTERVALO, nivel=NIVEL_INTERVALO, semilla=SEMILLA_DETECCION,
                  clase_positiva='ictal'):
    """Intervalo de confianza de la AUC sorteando PACIENTES con reemplazo (los clips de un paciente van juntos).

    Devuelve (inferior, superior). Es como repetir el examen con otros pacientes parecidos: si la AUC cambia mucho
    de un sorteo a otro, el intervalo sale ancho y la cifra es poco segura.
    """
    rng = np.random.default_rng(semilla)
    grupos = [g for _, g in notas.groupby('patient')]
    notas_p = [g.nota.to_numpy(float) for g in grupos]
    y_p = [(g.clase == clase_positiva).to_numpy() for g in grupos]
    valores = []
    for _ in range(veces):
        elegidos = rng.integers(0, len(grupos), len(grupos))
        valores.append(auc(np.concatenate([notas_p[i] for i in elegidos]), np.concatenate([y_p[i] for i in elegidos])))
    valores = np.array(valores, dtype=float)
    cola = (1 - nivel) / 2 * 100
    return tuple(np.nanpercentile(valores, [cola, 100 - cola]))


def alarmas_falsas(notas_inter, umbral=UMBRAL_DETECCION):
    """Cuántas alarmas suenan en el 💤: en cada tramo, los clips por encima del umbral seguidos cuentan como una."""
    if notas_inter.empty:
        return 0
    n = notas_inter.sort_values(['id_tramo', 'clip_desde_s'])
    arriba = (n.nota >= umbral).to_numpy()
    nuevo_tramo = (n.id_tramo != n.id_tramo.shift()).to_numpy()
    empieza = arriba & (nuevo_tramo | ~np.r_[False, arriba[:-1]])
    return int(empieza.sum())


def cifras(notas, umbral=UMBRAL_DETECCION, clase_positiva='ictal', con_intervalo=True):
    """Todas las cifras de un examen (una fila). notas: tabla de modelo_general.tabla_notas()."""
    y = (notas.clase == clase_positiva).to_numpy()
    arriba = (notas.nota >= umbral).to_numpy()
    ictal, inter = notas[y], notas[~y]
    detectadas = ictal.assign(arriba=arriba[y]).groupby('crisis_id').arriba.any()
    horas_inter = inter.segundos.sum() / HORA_S
    fila = {
        'pacientes': notas.patient.nunique(),
        'crisis': int(detectadas.size),
        'clips ⚡': int(y.sum()), 'clips 💤': int((~y).sum()),
        'horas 💤': horas_inter,
        'AUC': auc(notas.nota, y),
    }
    if con_intervalo:
        fila['AUC inf'], fila['AUC sup'] = intervalo_auc(notas, clase_positiva=clase_positiva)
    fila.update({
        'sensibilidad (clip)': float(arriba[y].mean()) if y.any() else np.nan,
        'especificidad (clip)': float((~arriba[~y]).mean()) if (~y).any() else np.nan,
        'crisis detectadas': float(detectadas.mean()) if detectadas.size else np.nan,
        'falsas alarmas/h': alarmas_falsas(inter, umbral) / horas_inter if horas_inter > 0 else np.nan,
    })
    return fila


def curva_roc(nota, y):
    """Puntos de la curva ROC: (falsos positivos, verdaderos positivos), de umbral alto a bajo."""
    nota, y = np.asarray(nota, dtype=float), np.asarray(y).astype(bool)
    orden = np.argsort(-nota, kind='mergesort')
    tp = np.r_[0, np.cumsum(y[orden])] / max(y.sum(), 1)
    fp = np.r_[0, np.cumsum(~y[orden])] / max((~y).sum(), 1)
    return fp, tp


def punto_umbral(nota, y, umbral=UMBRAL_DETECCION):
    """Dónde cae el umbral en la curva ROC: (falsos positivos, verdaderos positivos)."""
    nota, y = np.asarray(nota, dtype=float), np.asarray(y).astype(bool)
    return float((nota[~y] >= umbral).mean()), float((nota[y] >= umbral).mean())
