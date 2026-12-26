"""
Parámetros de la red general de 🧒 CHB-MIT (F03.04.CHB): red, entrenamiento, semillas y normalización.

Motivo para cambiar: que cambie algún ajuste de la red general o de su entrenamiento.

Todo se fija AQUÍ, ANTES de mirar el examen, igual que los ajustes de XGBoost en linea_base/parametros.py. Si se
probaran 20 ajustes y se eligiera el que mejor sale en el examen, la nota saldría inflada.
"""

from tfm_comun.red.redes.gru_clip import ARQUITECTURA_GRU_CLIP

# La red: GRU segundo a segundo (red/redes/gru_clip.py). Pequeña (unos 70.000 números que aprender) porque hay
# pocos datos: unos miles de clips entre todos los niños.
ARQUITECTURA = dict(ARQUITECTURA_GRU_CLIP)

# Cuántas redes generales:
#   None -> una por PERSONA: la red de cada niño se entrena con todos los demás (chb01 y chb21 van juntos, son
#           la misma niña). Es la opción con más datos por red: la del resultado final del TFM.
#   un número (p. ej. 4) -> los niños se reparten en ese número de grupos; cada red sirve para los niños de un
#           grupo y aprende con los otros. Más rápido: para probar y ajustar.
N_GRUPOS = None

# Normalización de los clips (red/clips/normalizar.py). 'paciente': a cada canal y frecuencia se le resta la media
# de SU niño. En una red general hace falta: cada niño tiene su "volumen" (edad, electrodos, cráneo) y, sin
# restarlo, la red aprendería a distinguir niños en vez de momentos. La media del niño del examen sale SOLO de su
# estudio de cada ronda (sin etiquetas y sin el examen), como dice F03.01.
NORMALIZACION_RED = 'paciente'

# Entrenamiento de cada red general
ENTRENO_GENERAL = {
    'epocas_max': 30,       # como mucho 30 pasadas por todos los clips de entrenamiento
    'paciencia': 5,         # se para si en 5 épocas seguidas no mejora la validación
    'tamano_lote': 128,     # clips por paso
    'lr': 1e-3,             # tasa de aprendizaje (lo grande que es cada paso)
    'weight_decay': 1e-2,   # empuja los pesos hacia 0 (menos memorizar)
    'reflejo': 0.5,         # la mitad de los clips de cada lote se reflejan izquierda <-> derecha
}

# Validación (para saber cuándo parar): de cada niño de ENTRENAMIENTO se aparta su última crisis (su ⏳ y su 💤 del
# mismo pliegue). La red no aprende con ella: solo se mira para elegir la mejor época. El niño del examen no
# aparece en ningún momento.
CRISIS_VALIDACION_POR_NINO = 1

# Semillas: cada red general se entrena varias veces con semillas distintas y la nota es la MEDIA de todas. Con
# pocos datos, una red sola "baila" según con qué pesos empieza; la media es más estable.
SEMILLAS = (0, 1, 2)

LOTE_PUNTUAR = 1024         # clips por paso al poner nota (sin aprender: cabe más)

# ---- Ajuste a cada niño (F03.05.CHB) ----
# En cada ronda, la red general del niño se copia y se afina con el ESTUDIO de esa ronda (sus crisis y su 💤
# emparejado). Pocas épocas y pasos pequeños: se quiere "acercar" la red al niño, no que olvide lo aprendido de los
# demás ni que memorice sus pocas crisis. Número de épocas FIJO: no se puede elegir con el examen, y dentro del
# estudio hay muy pocas crisis para separar otra validación.
AJUSTE = {'epocas': 5, 'lr': 3e-4, 'weight_decay': 1e-2, 'tamano_lote': 64, 'reflejo': 0.5}

# Comparación: la misma red, pero empezando DE CERO con las crisis del niño (sin lo aprendido de los demás). Más
# épocas y pasos más grandes, porque parte de nada. Sirve para ver si la red general aporta algo.
DESDE_CERO = {'epocas': 15, 'lr': 1e-3, 'weight_decay': 1e-2, 'tamano_lote': 64, 'reflejo': 0.5}

# ---- DCRNN por niño (F03.07.CHB) ----
# La red de grafos (red/redes/dcrnn_clip.py), entrenada en cada ronda con el estudio del niño, de dos formas:
#   desde cero      -> como la GRU desde cero (F03.05.CHB): 15 épocas, pasos de 0,001.
#   preentrenada    -> el codificador preentrenado sin etiquetas (F03.06) + una capa final nueva. La capa final parte
#                      de cero, así que necesita algo más que el ajuste de la GRU: 10 épocas, pasos de 0,0005.
# Fijados ANTES de mirar, igual que los demás.
DCRNN_DESDE_CERO = {'epocas': 15, 'lr': 1e-3, 'weight_decay': 1e-2, 'tamano_lote': 64, 'reflejo': 0.5}
DCRNN_PREENTRENADA = {'epocas': 10, 'lr': 5e-4, 'weight_decay': 1e-2, 'tamano_lote': 64, 'reflejo': 0.5}

# ---- GRU desde cero con el entrenamiento elegido por niño (F03.08.CHB) ----
# Unas pocas formas de entrenar, fijadas ANTES de mirar. En cada ronda de cada niño se elige una SOLO con sus
# minirrondas (la AUC de las crisis del estudio dejadas fuera); el examen no interviene. Si empatan o no se puede
# medir, se queda la de F03.05.CHB ('e15_m64').
CONFIGS_GRU = {
    'e5_m32': {'epocas': 5, 'memoria_gru': 32},
    'e15_m32': {'epocas': 15, 'memoria_gru': 32},
    'e30_m32': {'epocas': 30, 'memoria_gru': 32},
    'e5_m64': {'epocas': 5, 'memoria_gru': 64},
    'e15_m64': {'epocas': 15, 'memoria_gru': 64},
    'e30_m64': {'epocas': 30, 'memoria_gru': 64},
}
CONFIG_GRU_POR_DEFECTO = 'e15_m64'
