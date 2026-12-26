"""
Parámetros de F00.01.TUSZ (comprobaciones antes de rehacer la detección), fijados ANTES de mirar.

Motivo para cambiar: que cambien los umbrales con los que se decide cada comprobación o qué canales se miran.
"""

CARPETA = '01_antes_de_rehacer'
SEMILLA = 42

# ---- Montajes (equipos) que se comparan ----
# 02_tcp_le: el de 69 de las 71 ausencias de 🔵 train + 🟡 dev. 01_tcp_ar: el de las 49 ausencias de 🟢 eval.
MONTAJE_AUSENCIAS = '02_tcp_le'
MONTAJE_EVAL = '01_tcp_ar'

# ---- A · ¿Se adivina el montaje con solo 💤? ----
MAX_CLIPS_POR_PACIENTE = 300         # 💤 de 🟡 dev por paciente (sorteo con SEMILLA): que ninguno mande
PLIEGUES_MONTAJE = 5                 # pliegues por paciente: el modelo nunca ve al paciente que adivina
NORMALIZACIONES_MONTAJE = ('ninguna', 'clip_canal')   # con el volumen y sin él (solo la forma del espectro)
# Cómo se lee la AUROC del modelo que adivina el montaje (como el semáforo de F02.04.TUSZ)
AUROC_NO_SE_VE = 0.55                # por debajo: el montaje no deja huella en el 💤
AUROC_SE_VE_MUCHO = 0.70             # por encima: el equipo se reconoce con facilidad

# ---- B · La nota del detector antiguo en el 💤 ----
NOTA_ALTA = 0.5                      # una nota por encima "le parece crisis" al detector
MODELOS_DETECTOR = ('nota_xgboost', 'nota_dcrnn')
VECES_MAS_ALTA = 1.5                 # si el 💤 de MONTAJE_AUSENCIAS pasa NOTA_ALTA al menos estas veces más que el de
                                     # MONTAJE_EVAL (medianas por paciente), el detector ha aprendido algo del equipo

# ---- C · La punta-onda de las ausencias ----
# Canales frontocentrales: donde la punta-onda de una ausencia suele ser más clara
CANALES_PUNTA_ONDA = ('FP1-F3', 'F3-C3', 'FP2-F4', 'F4-C4')
BANDA_PUNTA_ONDA_HZ = (2.0, 4.5)     # dónde se busca el pico del ritmo de la ausencia (~3 Hz)
SEGUNDOS_WELCH = 2                   # ventana del espectro (2 s: 0,5 Hz de resolución)
MINUTOS_FONDO = 10                   # minutos de 💤 de cada paciente para su fondo (los primeros de sus tramos)
PACIENTE_EVAL = 'aaaaafcf'

# ---- D · 💤 propio de cada paciente con ausencias ----
MINUTOS_PROPIOS_POCOS = 15           # con menos, ese paciente apenas tiene con qué compararse
