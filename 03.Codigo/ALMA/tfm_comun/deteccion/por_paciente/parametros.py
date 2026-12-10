"""
Parámetros del detector por paciente (F03.11.TUSZ): todo se fija AQUÍ, antes de mirar.

Motivo para cambiar: que cambie qué pacientes entran, cómo se afina el detector o qué recetas se prueban.

⚠️ 🟡 dev ya se ha usado para elegir reglas (F03.07-F03.10.TUSZ): esto es un ESTUDIO DE DESARROLLO. El procedimiento
que gane se aplicará tal cual a los pacientes de 🟢 eval al cerrar la Fase 3.
"""

CARPETA = '11_por_paciente'

# ---- Qué se examina ----
# Una sesión se examina con el detector propio cuando el paciente ya ha tenido al menos MIN_CRISIS_PASADO crisis en
# sus sesiones ANTERIORES (es lo que podría haber aprendido la app). Con 1: el detector se afina desde la primera
# crisis confirmada. Un paciente entra si tiene alguna sesión de examen con al menos una crisis.
MIN_CRISIS_PASADO = 1

# ---- Los clips con los que se afina (aprender.py) ----
MIN_SEGUNDOS_CRISIS = 6       # un clip ⚡ enseña si tiene al menos 6 de sus 12 s de crisis (sus bordes son dudosos).
                              # Si una crisis no tiene ninguno así (muy corta), se usa su clip con más crisis.
MARGEN_CRISIS_S = 60          # el 💤 que enseña está a más de 60 s de cualquier crisis (como los casi crisis, F03.09)
NOTA_CASI_PROPIA = 0.50       # el 💤 del paciente con nota general ≥ 0,50 son SUS casi crisis: entran todos (hasta el tope)
MAX_INTERICTAL = 3000         # como mucho 3000 clips 💤 por afinado (sus casi crisis primero; el resto, al azar)
SEMILLA_MUESTRA = 42

# ---- Cómo se afina ----
# La DCRNN: se copia la red general (cada una de sus 3 semillas) y se entrena unas pocas épocas con pasos pequeños,
# como el ajuste a cada niño de 🧒 CHB-MIT (red/por_nino/parametros.AJUSTE). Se quiere ACERCAR la red al paciente,
# no que olvide lo aprendido de los demás. Épocas fijas: no hay crisis de sobra para separar una validación.
# 'reflejo' = el espejo izquierda <-> derecha: la red general ya aprendió con él (ENTRENO['reflejo'] = 0,5) y se
# mantiene al afinar.
AJUSTE_RED = {'epocas': 5, 'lr': 3e-4, 'weight_decay': 1e-2, 'tamano_lote': 64, 'reflejo': 0.5}
# El XGBoost: se le AÑADEN árboles que aprenden solo con los clips del paciente (los 400 generales no se tocan).
ARBOLES_PROPIOS = 50

# ---- Aumento de datos (solo al afinar; el examen es siempre con clips reales sin tocar) ----
PASO_RECORTE_S = 3            # recortes desplazados: clips que empiezan 3, 6 y 9 s más tarde (×4 ejemplos por crisis)
PROBABILIDAD_TAPAR_CANAL = 0.10   # tapado: cada canal de cada clip se apaga con probabilidad 0,10 (1 de cada 10)

# ---- La escalera: una receta por peldaño, UN cambio cada vez ----
#   p0_general   -> el detector general (F03.10 + cadena F03.08); la retroalimentación empieza de cero en el examen.
#   p1_memoria   -> + la retroalimentación RECUERDA el umbral de las sesiones anteriores (la app no se "resetea").
#   p2_red_propia -> + la DCRNN afinada con sus sesiones pasadas (el XGBoost sigue siendo el general).
#   p3_xgb_propio -> + el XGBoost también aprende de él (árboles propios).
#   p4_recortes  -> + recortes desplazados de sus crisis al afinar.
#   p5_tapado    -> + tapar canales al azar al afinar.
# Cada receta se monta sobre lo que se QUEDÓ antes (como la escalera de F03.08.TUSZ): si un cambio no mejora, el
# siguiente peldaño no lo lleva. Excepción: p3-p5 son mejoras del afinado y necesitan la red propia, así que la
# llevan aunque p2 no se quedara (se dice en la tabla).
RECETA_BASE = {'memoria': False, 'red_propia': False, 'xgb_propio': False, 'recortes': False, 'tapado': False}
PELDANOS = {
    'p0_general': None,
    'p1_memoria': 'memoria',
    'p2_red_propia': 'red_propia',
    'p3_xgb_propio': 'xgb_propio',
    'p4_recortes': 'recortes',
    'p5_tapado': 'tapado',
}
NECESITAN_RED_PROPIA = ('xgb_propio', 'recortes', 'tapado')

# ---- Peldaño extra, AÑADIDO DESPUÉS DE MIRAR (2026-12-04) ----
# En la primera ejecución ganó p3 (red + XGBoost propios), pero p2 (solo la red propia) EMPEORABA: la mejora parece
# venir del XGBoost propio. Se prueba el XGBoost propio SIN afinar la red (la DCRNN sigue siendo la general).
# Se monta sobre la receta elegida en la escalera, cambiando solo lo que se indica aquí.
PELDANOS_EXTRA = {
    'p6_solo_xgb': {'red_propia': False, 'xgb_propio': True},
}
# Regla fijada ANTES de ejecutarlo: el peldaño extra es MÁS SIMPLE (no entrena redes: más rápido y ligero en la app),
# así que sustituye a la receta elegida si NO ES PEOR por pliegues: pierde como mucho MARGEN_SIMPLE_CRISIS crisis y
# sube las falsas alarmas como mucho un MARGEN_SIMPLE_FALSAS (10 %). Son los mismos márgenes que usa la escalera
# para decir que un cambio "mejora", pero al revés: aquí se pide no perder más de eso.
MARGEN_SIMPLE_CRISIS = 5
MARGEN_SIMPLE_FALSAS = 0.10

# Examen extra: "dejar fuera una sesión" (cada sesión se examina con un detector afinado con TODAS las demás del
# paciente, también las de después). Es lo mismo que "dejar fuera una crisis" de 🧒 CHB-MIT. Es lo más lento: un
# afinado por sesión. Solo para la receta elegida.
HACER_DEJAR_FUERA = True

# ---- Regla de seguridad, AÑADIDA DESPUÉS DE MIRAR (2026-12-04, tras la segunda ejecución) ----
# p3 mejoró en conjunto, pero empeoró a algunos pacientes (sobre todo con 2-4 crisis conocidas) y la mejora venía de
# tres pacientes. p7 = la receta elegida, pero cada sesión usa el detector propio SOLO si en las sesiones de examen
# ANTERIORES de ese paciente separó mejor sus crisis (AUC) que el general; si no, el general (seguro.py).
PELDANO_SEGURO = 'p7_seguro'
MARGEN_SEGURO_AUC = 0.0      # basta con que el propio sea mejor (sin margen): fijado antes de ejecutar p7
# Regla fijada ANTES de ejecutarlo: p7 sustituye a la receta elegida si por pliegues NO ES PEOR (mismos márgenes que
# p6: pierde como mucho MARGEN_SIMPLE_CRISIS crisis y sube las falsas alarmas como mucho MARGEN_SIMPLE_FALSAS) Y deja
# MENOS pacientes que empeoran frente al general (es su razón de ser: que nadie salga perdiendo).
