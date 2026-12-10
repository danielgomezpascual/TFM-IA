"""
Parámetros del preentreno sin etiquetas de la DCRNN (F03.06), fijados ANTES de mirar.

Motivo para cambiar: que cambie cuántos clips se usan, de dónde salen o cómo se entrena.
"""

from tfm_comun.red.redes.dcrnn_clip import ARQUITECTURA_DCRNN_CLIP

CORPUS_PREENTRENO = 'tusz'           # de dónde salen los clips
PARTICION = 'train'                  # SOLO 🔵 train: 🟡 dev y 🟢 eval quedan limpios para cuando 🏥 TUSZ use esta red
N_CLIPS = 60_000                     # clips en total (12 s cada uno: unas 200 horas de EEG)
MAX_POR_PACIENTE = 400               # tope por paciente, para que ninguno mande
FRACCION_VALIDA = 0.1                # parte de los PACIENTES que solo sirve para saber cuándo parar
NORMALIZACION_PREENTRENO = 'paciente'   # la misma que usará cada niño de 🧒 CHB-MIT (red/por_nino/parametros.py)
ARQUITECTURA = dict(ARQUITECTURA_DCRNN_CLIP)
ENTRENO_PREENTRENO = {'epocas_max': 20, 'paciencia': 3, 'tamano_lote': 128, 'lr': 1e-3, 'weight_decay': 1e-2,
                      'reflejo': 0.5}
SEMILLA_PREENTRENO = 0
