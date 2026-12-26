"""
Parámetros de la red general de 🏥 TUSZ (F03.03.TUSZ): red, entrenamiento, semillas, normalización y validación.

Motivo para cambiar: que cambie algún ajuste de la red general de 🏥 TUSZ o de su entrenamiento.

Todo se fija AQUÍ, antes de mirar 🟢 eval. Se pueden comparar variantes en 🟡 dev, como con XGBoost (F03.02.TUSZ).
"""

from tfm_comun.red.redes.dcrnn_clip import ARQUITECTURA_DCRNN_CLIP
from tfm_comun.red.redes.gru_clip import ARQUITECTURA_GRU_CLIP

# La red: la misma GRU segundo a segundo que en 🧒 CHB-MIT (red/redes/gru_clip.py). Con clips de 12 s lee 12 pasos.
ARQUITECTURA = dict(ARQUITECTURA_GRU_CLIP)

# Normalización de los clips (red/clips/normalizar.py). 'ninguna' = el volumen real (log10 de µV), como XGBoost en
# F03.02.TUSZ: allí normalizar por clip bajaba la AUC (en una crisis el volumen sube de verdad). Se puede comparar con
# 'paciente' (a cada canal y frecuencia se le resta la media de su paciente, sin mirar la clase).
NORMALIZACION_RED = 'ninguna'

# Entrenamiento. Hay ~17.000 clips para aprender: más que en 🧒 CHB-MIT, así que los lotes pueden ser mayores.
ENTRENO = {
    'epocas_max': 30,       # como mucho 30 pasadas por todos los clips de entrenamiento
    'paciencia': 5,         # se para si en 5 épocas seguidas no mejora la validación
    'tamano_lote': 256,     # clips por paso
    'lr': 1e-3,             # tasa de aprendizaje (lo grande que es cada paso)
    'weight_decay': 1e-2,   # empuja los pesos hacia 0 (menos memorizar)
    'reflejo': 0.5,         # la mitad de los clips de cada lote se reflejan izquierda <-> derecha
}

# Validación (para saber cuándo parar): un 10 % de los PACIENTES del entrenamiento se apartan (como Tang et al., 2022,
# que dividen train 90/10 por paciente). La red no aprende con ellos: solo se mira su AUC para elegir la mejor época.
# Así 🟡 dev no se usa para parar y su nota no sale inflada.
FRACCION_VALIDACION = 0.10

# Semillas: cada red se entrena varias veces con semillas distintas y la nota es la MEDIA. Una red sola "baila" según
# con qué pesos empieza; la media es más estable (Tang también promedia 5 semillas).
SEMILLAS = (0, 1, 2)

# Poner nota: los exámenes tienen cientos de miles de clips (~1,6 GB en 🟡 dev); se leen por partes de 20.000.
PARTE_EXAMEN = 20000
LOTE_PUNTUAR = 2048

# ---- Escalera de la GRU (F03.04.TUSZ) ----
# La GRU de F03.03.TUSZ perdió frente a XGBoost (pliegues: 0,82 frente a 0,88) y paró muy pronto (en 🟡 dev, mejor
# época 1-2). Se prueban unos pocos cambios, UNO por peldaño y acumulándose, fijados ANTES de mirar. Se elige el
# peldaño con más AUC en los pliegues (con empate, el más sencillo); 🟢 eval no interviene.
#   p0_base       -> la GRU de F03.03.TUSZ tal cual (se reutilizan sus notas, no se entrena).
#   p1_global     -> + normalización z global con los clips de entrenamiento (como Tang): entrada a la misma escala.
#   p2_lenta      -> + pasos más pequeños (lr 3e-4), más paciencia (8) y hasta 50 épocas: que no pare por un salto.
#   p3_valida20   -> + un 20 % de los pacientes para validar (en vez del 10 %): validación menos ruidosa.
PELDANOS_GRU = {
    'p0_base': {'normalizacion': NORMALIZACION_RED, 'ajustes': None, 'fraccion_validacion': FRACCION_VALIDACION},
    'p1_global': {'normalizacion': 'global', 'ajustes': None, 'fraccion_validacion': FRACCION_VALIDACION},
    'p2_lenta': {'normalizacion': 'global', 'ajustes': {'lr': 3e-4, 'paciencia': 8, 'epocas_max': 50},
                 'fraccion_validacion': FRACCION_VALIDACION},
    'p3_valida20': {'normalizacion': 'global', 'ajustes': {'lr': 3e-4, 'paciencia': 8, 'epocas_max': 50},
                    'fraccion_validacion': 0.20},
}
EMPATE_PELDANO = 0.005      # diferencia de AUC por debajo de la cual dos peldaños se consideran iguales

# ---- Escalera de la DCRNN (F03.05.TUSZ) ----
# La red de grafos de Tang (red/redes/dcrnn_clip.py), con el MISMO entrenamiento que la GRU elegida en F03.04.TUSZ
# (ENTRENO, 10 % de validación). El preentreno de F03.06 se hizo con normalización POR PACIENTE y la GRU ganó con la
# GLOBAL: para saber qué ayuda, un cambio por peldaño (d0-d2 fijados ANTES de mirar):
#   d0_cero_global   -> DCRNN desde cero + normalización global: compara la RED con la GRU (misma normalización).
#   d1_cero_paciente -> + normalización por paciente (la del preentreno): mide qué hace la normalización.
#   d2_preentrenada  -> + el codificador preentrenado de F03.06 (por paciente): mide qué aporta el preentreno.
# Con 'paciente', la media de cada paciente sale de TODOS sus clips del examen natural (sin mirar la clase), también
# al entrenar (red/general/medias_paciente.py): así la red ve la misma escala al aprender que al examinar.
#
# AÑADIDO DESPUÉS DE MIRAR (prueba rápida del 2026-12-02, 1 semilla, solo 🟡 dev): la normalización por paciente
# hundió a la DCRNN (0,889 frente a 0,949 de d0), así que el preentreno (d2) se midió en desventaja. Se añade:
#   d3_preentrenada_global -> d0 + el preentreno REPETIDO con normalización global (mismos clips, misma red y mismo
#                             entrenamiento que F03.06; preentreno_clips/con_normalizacion.py). Se compara con d0.
# 'preentreno' dice con qué codificador se empieza: None (desde cero), 'paciente' (el de F03.06) o 'global'.
ARQUITECTURA_DCRNN = dict(ARQUITECTURA_DCRNN_CLIP)
PELDANOS_DCRNN = {
    'd0_cero_global': {'normalizacion': 'global', 'preentreno': None, 'ajustes': None,
                       'fraccion_validacion': FRACCION_VALIDACION},
    'd1_cero_paciente': {'normalizacion': 'paciente', 'preentreno': None, 'ajustes': None,
                         'fraccion_validacion': FRACCION_VALIDACION},
    'd2_preentrenada': {'normalizacion': 'paciente', 'preentreno': 'paciente', 'ajustes': None,
                        'fraccion_validacion': FRACCION_VALIDACION},
    'd3_preentrenada_global': {'normalizacion': 'global', 'preentreno': 'global', 'ajustes': None,
                               'fraccion_validacion': FRACCION_VALIDACION},
}
PELDANOS_DESPUES_DE_MIRAR = ('d3_preentrenada_global',)   # se dice en las tablas y en las conclusiones
