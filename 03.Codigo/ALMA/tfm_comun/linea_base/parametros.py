"""
Parámetros de la línea base (F03.02): qué se mide de cada clip y cómo se configura XGBoost.

Motivo para cambiar: que cambie una banda, una medida, una normalización o un ajuste de XGBoost.

Todo se fija AQUÍ, ANTES de ver el examen. Si se eligiera mirando el examen (probar 20 ajustes y quedarse con el que
mejor sale), la nota saldría inflada: sería como repetir un examen hasta aprobarlo.

Imagen: fase_03_prediccion/chbmit/img/de_clip_a_medidas.png
"""

# Bandas de frecuencia (Hz), [desde, hasta). El clip de F02.05 tiene de 1 a 40 Hz, de 1 en 1 (40 columnas).
# Son las bandas clásicas (senal/bandas.py), recortadas a lo que hay en el clip.
BANDAS_CLIP_HZ = {
    'delta': (1, 4),     # 1, 2, 3 Hz
    'theta': (4, 8),     # 4-7 Hz
    'alfa': (8, 13),     # 8-12 Hz
    'beta': (13, 30),    # 13-29 Hz
    'gamma': (30, 41),   # 30-40 Hz
}

# Qué se mide de cada banda y canal a lo largo de los 60 pasos (segundos) del clip
MEDIDAS = {
    'nivel': 'cuánta potencia tiene la banda, de media en el clip (log10 de µV)',
    'variacion': 'cuánto sube y baja la banda de un segundo a otro dentro del clip (desviación típica)',
}

# Normalizaciones (F02.05, F02.07) que se calculan. La PRINCIPAL se fija antes de mirar: 'ninguna', porque F02.05
# vio que el volumen real separa más las clases en 🧒 CHB-MIT (0,58 frente a 0,53 con 'clip'). 'clip' se mira solo
# como comprobación. 'paciente' no se usa: en un modelo por niño, restar la media del niño mueve todos sus clips
# lo mismo y los árboles no cambian. 'clip_canal' borra casi toda la diferencia (F02.05), así que tampoco.
NORMALIZACION_PRINCIPAL = 'ninguna'
NORMALIZACIONES_LINEA_BASE = ('ninguna', 'clip')

# XGBoost: ajustes fijos y prudentes (cada ronda tiene pocos cientos de clips para aprender).
#   max_depth 3: cada árbol hace como mucho 3 preguntas seguidas (árboles pequeños = menos memorizar).
#   200 árboles con learning_rate 0,05: cada árbol corrige un poco a los anteriores.
#   subsample / colsample 0,8: cada árbol ve el 80 % de los clips y de las medidas (más robusto).
# No se buscan los mejores ajustes: dentro de cada niño no hay clips de sobra para separar un "examen de prueba".
AJUSTES_XGBOOST = {'max_depth': 3, 'n_estimators': 200, 'learning_rate': 0.05}

SEMILLA_LINEA_BASE = 42
