"""
Parámetros de F03.19.CHB, fijados el 2026-12-22 antes de ejecutarlo.

Motivo para cambiar: que cambien los modelos del cierre, los listones o cuándo una respuesta es "sí".

Ojo con lo que ya se había visto: las preguntas 1, 2 y 3 salen de las notas de F03.18.CHB, que ya se habían mirado. Lo único nuevo es la 4,
estudiar solo con el pasado. El modelo oficial no se elige aquí: es XGBoost porque la GRU no pasó el listón de F03.18.CHB.
"""

CARPETA = '19_cierre_justo'
OFICIAL, SECUNDARIO = 'X', 'G'
MODELOS = {'X': 'X · XGBoost, el modelo oficial', 'G': 'G · GRU, la que promete'}
CONTROLES = {'momento': '🕒 solo el momento de la grabación', 'reloj': '⏰ solo la hora y la última crisis'}
VARIANTE_GRU = {'G': (False, False)}               # la de F03.18.CHB, con sus diez semillas

# ---- Pregunta 3: a igual número de falsas alarmas, ¿quién avisa de más crisis? ----
LISTONES = tuple(round(0.05 * i, 2) for i in range(1, 20))    # de 0,05 a 0,95
FA_OBJETIVO = (1.0, 0.8, 0.6, 0.4)                 # falsas alarmas por hora que se aceptan
PARECIDAS_FA = 0.1                                 # si las FA/h que salen difieren más que esto, los dos modelos no se comparan

# ---- En qué niños se ve la señal (solo describe, no decide) ----
AUC_CLARA = 0.7                                    # y además por encima de los dos controles

# ---- Pregunta 4: estudiar solo con el pasado ----
MIN_CRISIS_ANTES = 1                               # crisis anteriores que hacen falta para poder estudiar
MIN_CALMA_ANTES = 30                               # y minutos de calma anteriores

# ---- Cuándo la respuesta es "sí" ----
ALFA = 0.05                                        # avisa de más crisis que el azar (prueba conjunta)
