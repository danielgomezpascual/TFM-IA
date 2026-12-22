"""
Las cuatro FORMAS de convertir la nota del modelo en una alarma (F03.03.CHB), fijadas ANTES de mirar el examen.

Motivo para cambiar: que cambie alguna forma de alarmar o cómo se calcula el umbral propio de cada niño.

Imagen: fase_03_prediccion/chbmit/img/cuatro_formas_alarma.png

Por qué hacen falta: en F03.02.CHB, con la forma A, el modelo pitaba en la calma 1,4 veces por hora, porque la nota
de UN minuto suelto pasa de 0,5 a menudo (el EEG es ruidoso). Como una alarma de humo que salta al tostar pan.

    A · actual        -> pita si la nota de UN minuto llega a 0,5 (el protocolo de umbrales_chbmit.py).
    B · suavizada     -> pita si la MEDIA de los últimos 10 min llega a 0,5: un minuto suelto alto no basta.
    C · umbral propio -> cada niño tiene su umbral: el percentil 95 de sus notas de calma en el ESTUDIO (nunca por
                         debajo de 0,5). Para modelos que dan notas altas casi siempre.
    D · B + C         -> media de 10 min y umbral propio.

En todas, una alarma dura 30 min (refractario) y dice "la crisis llega entre 5 y 35 min después", como en F03.02.CHB.
Qué forma usa cada niño lo decide eleccion_alarma.py, solo con su estudio.
"""

import numpy as np

from tfm_comun.prediccion.umbrales_chbmit import SUAVIZADO_CAUSAL_S, UMBRAL_ALARMA

SUAVIZADO_LARGO_S = 10 * 60          # B y D: media de los últimos 10 min
PERCENTIL_UMBRAL_PROPIO = 95         # C y D: solo el 5 % de los minutos de calma del estudio pasan del umbral

FORMAS = {
    'A': {'nombre': 'actual', 'suavizado_s': SUAVIZADO_CAUSAL_S, 'umbral': 'fijo'},
    'B': {'nombre': 'suavizada (10 min)', 'suavizado_s': SUAVIZADO_LARGO_S, 'umbral': 'fijo'},
    'C': {'nombre': 'umbral propio', 'suavizado_s': SUAVIZADO_CAUSAL_S, 'umbral': 'propio'},
    'D': {'nombre': 'suavizada + umbral propio', 'suavizado_s': SUAVIZADO_LARGO_S, 'umbral': 'propio'},
}


def nombre_forma(forma):
    """'B' -> 'B · suavizada (10 min)'."""
    return f'{forma} · {FORMAS[forma]["nombre"]}'


def umbral_propio(notas_suaves_calma, percentil=PERCENTIL_UMBRAL_PROPIO, minimo=UMBRAL_ALARMA):
    """El umbral de un niño: el percentil de sus notas (ya suavizadas) de calma del estudio, nunca por debajo de 0,5.

    En sencillo: si en la calma su modelo da notas de 0,6-0,7, el umbral sube hasta donde solo 1 de cada 20 minutos
    de calma lo pasa. Si ya da notas bajas, se queda en 0,5 (como la forma A).
    """
    notas = np.asarray(notas_suaves_calma, dtype=float)
    notas = notas[~np.isnan(notas)]
    return float(max(minimo, np.percentile(notas, percentil))) if len(notas) else float(minimo)
