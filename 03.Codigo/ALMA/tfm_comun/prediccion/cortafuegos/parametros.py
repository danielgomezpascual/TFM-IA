"""
Parámetros de F03.24.CHB, fijados el 2026-12-24 antes de ejecutarlo.

Motivo para cambiar: que cambien la distancia, la receta de la candidata o cuándo una respuesta es "sí".

Ojo con lo que ya se había visto: la receta de la candidata (GRU + vigilia, 20 min) salió de una exploración de Claude CON ESTAS MISMAS CRISIS,
la mejor de más de 20 combinaciones. Aquí se examina UNA sola receta, congelada. Aunque pase, no es una demostración: faltan pacientes nuevos.
"""

import numpy as np

CARPETA = '24_cortafuegos'

# ---- El cortafuegos ----
# La calma ya se separa 8 h + 1 h del examen (justo/parametros.py). A los ⏳ de otras crisis no se les pedía nada: ahora, lo mismo.
DISTANCIA_H = 9

VERSIONES = {
    'corta': 'sin las crisis vecinas (el examen nuevo)',
    'gemela': 'con las vecinas, pero con las mismas crisis de estudio',
}

# ---- La candidata: una sola, congelada ----
LENTAS, RAPIDAS = 'delta', 'beta'                  # la lentitud es la fuerza de unas menos la de otras (bandas de linea_base/parametros.py)
SUAVIZADO_S = 20 * 60                              # media de los últimos 20 min (solo pasado)
MODELOS = {
    'G': 'G · la GRU',
    'G20': 'G20 · la GRU, media de 20 min',
    'V': 'V · solo vigilia (un número, sin aprender)',
    'C': 'C · GRU + vigilia, media de 20 min (la candidata)',
}
CONTROLES = {'momento': '🕒 solo el momento de la grabación', 'reloj': '⏰ solo la hora y la última crisis'}
CERCANIA = 'cercanía'                              # control nuevo: solo a cuántas horas está el ⏳ estudiado más próximo
CANDIDATA = 'C'

# ---- Las alarmas ----
LISTON_GRU = 0.8                                   # el oficial
LISTONES = tuple(np.round(np.arange(0.05, 1.0, 0.025), 3))

# ---- El semáforo (solo describe, no decide) ----
MEDIA_SEMAFORO_S = 30 * 60                         # la calma se resume en medias de 30 min, lo que dura un ⏳
ROJO, VERDE = 0.75, 0.50                           # rojo: el 25 % de la calma con más nota. verde: la mitad con menos

# ---- Cuándo la respuesta es "sí" ----
ALFA = 0.05                                        # Wilcoxon, persona a persona (chb01 y chb21 son la misma niña)
INFLA_AUC = 0.03                                   # la pista inflaba la nota si 'corta' baja esto o más frente a 'gemela', con p < ALFA
SUBIDA_AUC = 0.03                                  # la candidata tiene que subir esto o más frente a la GRU, con p < ALFA
