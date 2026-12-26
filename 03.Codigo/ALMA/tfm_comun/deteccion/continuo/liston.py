"""
El listón de la alarma del vigilante A (F04.13.TUSZ, 2026-12-16): con qué pesos se mezclan los modelos y contra qué se
mide el umbral ("el examen" o "lo normal de cada sesión").

Motivo para cambiar: que cambie cómo se calcula la nota de A antes de la regla de alarma.

    notas de la DCRNN y de XGBoost ──► (escala 'examen')  media de rangos con pesos ──► rango dentro del examen
                                   └─► (escala 'sesion')  logit - mediana de la sesión, / rango intercuartílico
                                                          ──► media con pesos ──► rango frente a 🟡 dev

En las dos, el resultado es un número de 0 a 1 ("qué parte de las notas de referencia queda por debajo") y la regla de
alarma de siempre (umbral relativo, segundos seguidos, fusión) se aplica igual. Nada usa etiquetas.
"""

import numpy as np
import pandas as pd

from tfm_comun.deteccion.continuo.alarmas import ReferenciaRangos, rango_propio
from tfm_comun.deteccion.continuo.parametros import LISTON_EPS, LISTON_MIN_CLIPS_SESION


def logit(nota, eps=LISTON_EPS):
    """El logit de la nota (recortada a [eps, 1 - eps]): estira los extremos, donde está el listón."""
    p = np.clip(np.asarray(nota, dtype=float), eps, 1 - eps)
    return np.log(p / (1 - p))


def _centro_y_escala(valores, grupos):
    """Mediana y rango intercuartílico (p75 - p25) de `valores` dentro de cada grupo, para cada fila."""
    s = pd.Series(valores)
    g = s.groupby(grupos)
    centro = g.transform('median').to_numpy(float)
    escala = (g.transform(lambda x: x.quantile(0.75)) - g.transform(lambda x: x.quantile(0.25))).to_numpy(float)
    return centro, escala, g.transform('size').to_numpy(int)


def estandar_por_sesion(clips, nota, min_clips=LISTON_MIN_CLIPS_SESION):
    """La nota de un modelo en "cuánto se sale de lo normal de su sesión": (logit - mediana) / rango intercuartílico.

    Sesión = paciente + sesión (cada vez que se conecta el EEG). Si la sesión tiene menos de min_clips clips, se usa lo
    normal del paciente (todas sus sesiones del examen); si tampoco llega, lo del examen entero.
    """
    x = logit(nota)
    paciente = clips.patient.astype(str).to_numpy()
    sesion = paciente + '/' + clips.session.astype(str).to_numpy()
    c_s, e_s, n_s = _centro_y_escala(x, sesion)
    c_p, e_p, n_p = _centro_y_escala(x, paciente)
    c_t, e_t = float(np.median(x)), float(np.quantile(x, 0.75) - np.quantile(x, 0.25))
    usa_sesion, usa_paciente = n_s >= min_clips, (n_s < min_clips) & (n_p >= min_clips)
    centro = np.where(usa_sesion, c_s, np.where(usa_paciente, c_p, c_t))
    escala = np.where(usa_sesion, e_s, np.where(usa_paciente, e_p, e_t))
    return ((x - centro) / np.maximum(escala, 1e-6)).astype(np.float32)


def nota_examen(clips, notas, peso_a):
    """Escala 'examen' (la de F04.07-F04.11.TUSZ): media de rangos con pesos (peso_a para el primer modelo) y su rango
    dentro del propio examen. Con peso_a = 1/2 es exactamente la mezcla de F04.11.TUSZ; con 1, el primer modelo solo."""
    a, b = notas
    ra, rb = ReferenciaRangos(a), ReferenciaRangos(b)
    return rango_propio(ra.nota(peso_a * ra.rango(a) + (1 - peso_a) * rb.rango(b)).astype(np.float32))   # como alarmas.mezcla()


def puntuacion_sesion(clips, notas, peso_a):
    """Escala 'sesion' sin el último paso: la media con pesos de las notas estandarizadas por sesión."""
    a, b = notas
    return peso_a * estandar_por_sesion(clips, a) + (1 - peso_a) * estandar_por_sesion(clips, b)


def nota_sesion(clips, notas, peso_a, referencia):
    """Escala 'sesion': la puntuación por sesión, como rango (0-1) frente a la de 🟡 dev (`referencia`, de
    ReferenciaRangos(puntuacion_sesion(dev...)))."""
    return referencia.rango(puntuacion_sesion(clips, notas, peso_a))
