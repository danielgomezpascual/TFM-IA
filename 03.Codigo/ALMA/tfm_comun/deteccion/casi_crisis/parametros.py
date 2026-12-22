"""
Parámetros de los casi crisis (F04.09.TUSZ y F04.10.TUSZ), fijados antes de reentrenar.

Motivo para cambiar: que cambie qué cuenta como casi crisis o cómo pesan al reentrenar.

⚠️ AÑADIDO DESPUÉS DE MIRAR (2026-12-03): se decidió al ver en F04.08.TUSZ que las falsas alarmas que quedan son,
sobre todo, EEG lento parecido a una crisis. Los casi crisis se buscan SOLO en 🔵 train: 🟡 dev sigue siendo un examen
limpio para decidir si el reentreno ayuda.
"""

# Qué es un casi crisis: un clip del EEG continuo de 🔵 train que...
NOTA_MINIMA_CASI = 0.50        # ...el detector actual (mezcla DCRNN + XGBoost) puntúa alto (zona de alarma)
MARGEN_CRISIS_S = 60           # ...está a más de 60 s de cualquier crisis anotada. En la Fase 2 se apartaban 5 min
                               #    alrededor de cada crisis; aquí solo 1 min, para incluir el EEG lento de después de
                               #    una crisis (es de lo que más se confunde), sin coger el final mal anotado de una.
MAX_CASI_POR_PACIENTE = 100    # como mucho 100 por paciente (los de nota más alta): que nadie acapare el reentreno
PICO_MAX_UV = 2000             # sin artefactos enormes ni clips planos: esos ya los quita el peldaño 2 de F04.08.TUSZ
PICO_MIN_UV = 5

# Variantes del reentreno: QUÉ casi crisis entran y CUÁNTO pesan. 'k0_sin_casi' es el detector actual, para comparar.
#
# Ronda 1 (primera ejecución, 2026-12-03): peso fijo por clip. Resultado: los 18.732 casi crisis eran más que todo el
#   entrenamiento de antes (16.759 clips), así que con peso 1 ya se llevaban el 53 % del peso (y el 77 % con peso 3).
#   La AUC de la mezcla cayó de 0,960 a 0,917 y 0,838: el detector empezó a confundir crisis de verdad. No ganó.
# Ronda 2 (AÑADIDA DESPUÉS DE MIRAR la ronda 1, 2026-12-03): se fija la PARTE DEL PESO TOTAL que se llevan los casi
#   crisis (no el peso de cada clip) y se usan solo los que están lejos de las crisis (como el 💤 normal: > 5 min),
#   o solo los de pacientes sin crisis, que eran los que más falsas alarmas daban.
#
# Claves de cada receta:
#   'ronda'            1 o 2 (solo para contarlo en las tablas).
#   'peso_clip'        peso fijo de cada casi crisis (ronda 1).
#   'fraccion'         parte del peso de 🔵 train que se llevan TODOS los casi crisis juntos (ronda 2), de 0 a 1.
#   'distancia_min_s'  solo casi crisis a más de estos segundos de cualquier crisis (los de ficheros sin crisis valen).
#   'solo_sin_crisis'  solo casi crisis de pacientes que no tienen ninguna crisis en 🔵 train.
DISTANCIA_LEJOS_S = 300        # 5 min: la misma distancia que el 💤 normal de la Fase 2

VARIANTES_CASI = {
    'k1_peso_1': {'ronda': 1, 'peso_clip': 1.0},
    'k2_peso_3': {'ronda': 1, 'peso_clip': 3.0},
    'k3_10pc_lejos': {'ronda': 2, 'fraccion': 0.10, 'distancia_min_s': DISTANCIA_LEJOS_S},
    'k4_20pc_lejos': {'ronda': 2, 'fraccion': 0.20, 'distancia_min_s': DISTANCIA_LEJOS_S},
    'k5_10pc_sin_crisis': {'ronda': 2, 'fraccion': 0.10, 'solo_sin_crisis': True},
}
SIN_CASI = 'k0_sin_casi'

# Umbrales que se prueban en F04.10.TUSZ (a TODAS las variantes, también k0). Más amplia que la de F04.07.TUSZ
# (0,30-0,95): un modelo reentrenado con casi crisis da notas más bajas en general.
#   - 2026-12-03, 2.ª ejecución: de 0,05 a 0,95 (con 0,30 de mínimo la curva de k1/k2 se cortaba).
#   - 2026-12-03, 3.ª ejecución: se añaden 0,005-0,04 por abajo: k2 eligió 0,05, el borde de la rejilla
#     (comprobación 8 de §10), y su cifra no era justa.
import numpy as _np
REJILLA_UMBRAL_REENTRENO = (0.005, 0.01, 0.02, 0.03, 0.04) + tuple(float(u) for u in _np.round(_np.arange(0.05, 0.951, 0.05), 2))

# ---- Con el examen en continuo con salto (F04.09-F04.10.TUSZ rehechos el 2026-12-15, versión ligera) ----
# Fijado ANTES de mirar (Dani y Claude, 2026-12-15). Lo de arriba es la versión de diciembre (clips de 12 s seguidos,
# notas de los modelos que habían visto a esos pacientes) y ya no se usa.
#
# De dónde salen: las notas de F04.06.TUSZ en el examen 'pliegues' del modelo principal (mezcla d4_doble + xgb_e0),
# donde cada paciente lo puntúa un modelo que NO lo vio al aprender. Solo pacientes de 🔵 train: 🟡 dev sigue limpio.
# Qué es una casi crisis: un clip 💤 que...
UMBRAL_RELATIVO_CASI = 0.99      # ...tiene la nota en el 1 % más alto de todo el examen (la zona de la alarma de F04.07)
DISTANCIA_CASI_S = 300           # ...está a más de 5 min de cualquier crisis del fichero (como el 💤 normal de la Fase 2;
                                 #    en diciembre ganó la variante "lejos"). Los ficheros sin crisis valen.
SEPARACION_CASI_S = 12           # ...y no se solapa con otra casi crisis elegida: una por cada 12 s (la de nota más alta)
                                 #    (con un clip cada 2 s, un mismo "zorro" sale en varios clips seguidos)
SIN_PACIENTES_CON_AUSENCIAS = True   # ...no es de un paciente con 🟩 absz: lo que confunde en ellos puede ser una
                                     #    ausencia sin anotar (hallazgo H5 del plan)
SIN_DESCARGAS_DUDOSAS = True     # ...no toca una descarga dudosa (posible punta-onda sin anotar, adaptador/dudosos.py)
# MAX_CASI_POR_PACIENTE, PICO_MAX_UV y PICO_MIN_UV: los de arriba (100 por paciente, pico entre 5 y 2.000 µV).
CARPETA_CASI = 'casi_crisis_f0409'   # sus clips y su fondo van en esta subcarpeta de los de F02.05.TUSZ

# El reentreno (F04.10.TUSZ): UNA sola variante, la que ganó en diciembre (k3: 10 % del peso, lejos de las crisis).
FRACCION_CASI = 0.10             # entre todas, las casi crisis se llevan el 10 % del peso de entrenamiento de 🔵 train
# Se reentrenan los dos modelos del principal, con sus mismas recetas: XGBoost E0 y la DCRNN d4_doble.
MODELOS_CASI = {'xgb_e0_casi': 'xgb_e0', 'd4_casi': 'd4_doble'}     # nombre nuevo -> modelo del que es copia
MEZCLA_CASI = ('d4_casi', 'xgb_e0_casi')
# Parada (antes del continuo, que cuesta ~2 h): si la AUC por clips de la mezcla en los pliegues (examen normal) baja
# más de esto frente a la del principal, el reentreno ha estropeado algo y no pasa a F04.06.TUSZ.
CAIDA_AUC_MAXIMA = 0.03
