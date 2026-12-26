"""
Parámetros del examen en continuo de 🏥 TUSZ (F03.06.TUSZ y F03.07.TUSZ): todo se fija AQUÍ, antes de mirar.

Motivo para cambiar: que cambie cómo se corta el EEG entero, la regla de alarma o el criterio para elegirla.

En sencillo: hasta F03.05.TUSZ el examen era de clips sueltos (⚡ crisis y 💤 lejos de ellas). El examen en continuo
recorre los ficheros ENTEROS, clip a clip, como lo haría un detector en un hospital. Ahí se mide lo que importa:
cuántas crisis se avisan y cuántas falsas alarmas hay al día.
"""

import numpy as np

from tfm_comun.adaptador.parametros import MIN_SEGUNDOS_CLIP, clip_s

CORPUS = 'tusz'
CLIP_S = clip_s(CORPUS)            # 12 s, como en F02.05 (los modelos se entrenaron con clips de 12 s)
DESCARTE_INICIO_S = 10             # los primeros 10 s de cada EDF no valen (arranque del filtro, como F02.05)
MIN_SEGUNDOS = MIN_SEGUNDOS_CLIP   # el último clip de un fichero se guarda si tiene al menos 2 s de señal

# Particiones que se preparan. 🟢 eval solo al final de la Fase 3 (con todo ya elegido), y entonces con modelos
# entrenados con 🔵 train + 🟡 dev.
PARTICIONES = ('dev',)

# ---- La regla de alarma (F03.07.TUSZ) ----
# Una ALARMA salta cuando la nota pasa del umbral en `seguidos` clips seguidos. Avisos separados por menos de
# `fusion_s` segundos se juntan en uno (una crisis que "parpadea" no da tres alarmas). Se prueban todas las
# combinaciones de esta rejilla, fijada antes de mirar:
REJILLA_UMBRAL = tuple(np.round(np.arange(0.30, 0.96, 0.05), 2))   # 0,30 · 0,35 · ... · 0,95
REJILLA_SEGUIDOS = (1, 2, 3, 4, 5)                                   # 12 a 60 s por encima del umbral
REJILLA_FUSION_S = (0, 30, 60)

# Criterio para elegir: con COMO MUCHO 12 falsas alarmas cada 24 horas (una cada dos horas), la regla que más crisis
# detecta. Empate de crisis -> menos falsas alarmas -> menos retraso.
#   - 2026-12-03, antes de mirar: 24 al día (una por hora).
#   - 2026-12-03, CAMBIADO DESPUÉS DE MIRAR (tras F03.08 y F03.10): 12 al día, para compararnos con los papers de TUSZ
#     (dan sus cifras con unas 5-10 falsas alarmas al día; el reto Neureka esperaba ~10). Siempre se enseñan también
#     las cifras con ≤ 6 y ≤ 24 (reducir/parametros.LIMITES_FALSAS_24H) y la curva entera.
MAX_FALSAS_24H = 12

# Entre qué modelos se elige (de más sencillo a más complejo) y cuáles se miran solo como referencia. Si dos
# candidatos detectan las mismas crisis, gana el de menos falsas alarmas y, si siguen empatados, el más sencillo.
CANDIDATOS = ('DCRNN', 'mezcla DCRNN + XGBoost')
REFERENCIAS = ('XGBoost', 'GRU', 'mezcla GRU + XGBoost')

# Cómo se cuenta (como el estándar de TUSZ, "any-overlap"):
#   - Una crisis está DETECTADA si alguna alarma la toca (aunque sea un segundo).
#   - Una FALSA ALARMA es una alarma que no toca ninguna crisis.
#   - RETRASO: desde que empieza la crisis hasta que salta la alarma (fin del último clip de los `seguidos`).
HORAS_DIA = 24
