"""
Parámetros de F03.20.CHB, fijados el 2026-12-22 antes de ejecutarlo.

Motivo para cambiar: que cambien los listones, cuándo se calla el sistema o qué cuenta como mejorar.

Ojo con lo que ya se había visto: los listones (0,75 y 0,8) se eligieron DESPUÉS de mirar las notas de F03.18.CHB, así que con el estudio de
siempre no son una prueba nueva. Lo que no se había mirado es callarse con este examen, y las mejoras con solo el pasado.
"""

CARPETA = '20_menos_alarmas'
MODELOS = {'X': 'X · XGBoost, el modelo oficial', 'G': 'G · GRU, la que promete'}
ESTUDIOS = {'siempre': 'de siempre', 'pasado': 'solo con el pasado'}
VARIANTE_GRU = {'G': (False, False)}               # la de F03.18.CHB

# ---- Mejora 1: el listón ----
LISTON_HOY = 0.5
LISTON = {'X': 0.75, 'G': 0.8}                     # vistos en F03.18.CHB y F03.19.CHB: con ellos XGBoost da ~0,6 FA/h y la GRU ~0,9

# ---- Mejora 2: callarse ----
AUC_PRACTICA = 0.6                                 # la de F03.11.CHB, fijada allí: no se ha tocado
SEMILLAS_PRACTICA = (100, 101, 102)                # tres redes por práctica: solo hay que decidir sí o no

FORMAS = {'hoy': 'como hoy', 'listón': '+ listón más alto', 'callarse': '+ callarse', 'las dos': '+ las dos mejoras'}

# ---- Qué es mejorar (la regla de F03.18.CHB) ----
ALFA = 0.05                                        # tiene que seguir avisando más que el azar
BAJADA_FA = 0.25                                   # quitar al menos un 25 % de las falsas alarmas
PERDIDA_CRISIS = 0.05                              # y perder 5 puntos de crisis o menos
