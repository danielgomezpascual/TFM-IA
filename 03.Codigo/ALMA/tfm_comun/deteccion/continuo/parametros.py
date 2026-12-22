"""
Parámetros del examen en continuo de 🏥 TUSZ (F04.06.TUSZ y F04.07.TUSZ): todo se fija AQUÍ, antes de mirar.

Motivo para cambiar: que cambie cómo se corta el EEG entero, la regla de alarma o el criterio para elegirla.

En sencillo: hasta F04.05.TUSZ el examen era de clips sueltos (⚡ crisis y 💤 lejos de ellas). El examen en continuo
recorre los ficheros ENTEROS, clip a clip, como lo haría un detector en un hospital. Ahí se mide lo que importa:
cuántas crisis se avisan y cuántas falsas alarmas hay al día.
"""

import numpy as np

from tfm_comun.adaptador.parametros import MIN_SEGUNDOS_CLIP, clip_s

CORPUS = 'tusz'
CLIP_S = clip_s(CORPUS)            # 12 s, como en F02.05 (los modelos se entrenaron con clips de 12 s)
DESCARTE_INICIO_S = 10             # los primeros 10 s de cada EDF no valen (arranque del filtro, como F02.05)
MIN_SEGUNDOS = MIN_SEGUNDOS_CLIP   # el último clip de un fichero se guarda si tiene al menos 2 s de señal

# Particiones que se preparan. 🟢 eval solo al final de la Fase 4 (con todo ya elegido), y entonces con modelos
# entrenados con 🔵 train + 🟡 dev.
PARTICIONES = ('dev',)

# ---- Examen en continuo con salto (plan "crisis débiles y cortas", decidido el 2026-12-15, opción B) ----
# Un clip de 12 s cada SALTO_S segundos (con solape), como los clips ⚡ de F02.05 (adaptador/parametros.SALTO_CRISIS_S):
# una crisis de 4 s cae entera dentro de varios clips, en distintas posiciones, y no se parte entre dos clips seguidos.
SALTO_S = 2
# Dos exámenes, con modelos que NO vieron al paciente al aprender:
#   'pliegues' -> 🔵 train + 🟡 dev, cada paciente con los modelos de su pliegue de F02.03.TUSZ (están los 12
#                 pacientes con ausencias). Los pacientes sin crisis no tienen pliegue (no están en el reparto ni
#                 entrenaron ningún modelo): se les asigna uno por turno (pliegue_sin_reparto()).
#   'dev'      -> 🟡 dev con los modelos que aprendieron con 🔵 train (ahí se elige la regla de alarma, F04.07.TUSZ).
EXAMENES_CONTINUO = ('pliegues', 'dev')
PARTICIONES_SALTO = ('train', 'dev')

# Los modelos que entran (opción B, 2026-12-15). El nombre es el de su columna de notas: nota_<nombre>.
#   XGBoost (F04.02.TUSZ): E0 (el elegido) y E1 (+ lo normal del paciente, candidato al continuo).
#   DCRNN (F04.05.TUSZ): d4_doble (la elegida) y d5_debiles (candidata). d3 se queda fuera (no mejora las ausencias).
XGBOOST_CONTINUO = {'xgb_e0': {'fondo': False, 'debiles': False}, 'xgb_e1': {'fondo': True, 'debiles': False}}
DCRNN_CONTINUO = ('d4_doble', 'd5_debiles')
# Las mezclas se hacen en F04.07.TUSZ con estas notas (media de rangos), siempre con el XGBoost elegido (E0).
MEZCLAS_CONTINUO = (('d4_doble', 'xgb_e0'), ('d5_debiles', 'xgb_e0'),
                    ('d4_doble', 'xgb_e1'))   # añadida DESPUÉS de mirar (2026-12-15): E1 ganó a E0 en la primera pareja

# ---- La regla de alarma (F04.07.TUSZ) ----
# Una ALARMA salta cuando la nota pasa del umbral en `seguidos` clips seguidos. Avisos separados por menos de
# `fusion_s` segundos se juntan en uno (una crisis que "parpadea" no da tres alarmas). Se prueban todas las
# combinaciones de esta rejilla, fijada antes de mirar:
REJILLA_UMBRAL = tuple(np.round(np.arange(0.30, 0.96, 0.05), 2))   # 0,30 · 0,35 · ... · 0,95
REJILLA_SEGUIDOS = (1, 2, 3, 4, 5)                                   # 12 a 60 s por encima del umbral
REJILLA_FUSION_S = (0, 30, 60)

# Con salto (examen de F04.06.TUSZ con SALTO_S): la regla se escribe en SEGUNDOS de evidencia, no en clips.
# "evidencia 0" = basta UN clip por encima del umbral (una ausencia de 4 s puede no dar para más);
# "evidencia 8" = la nota sigue por encima durante 8 s más (5 clips seguidos, uno cada 2 s).
# Cambiado DESPUÉS de mirar (2026-12-15, primera ejecución de F04.07.TUSZ con salto): con (0, 2, 4, 8, 12, 20) y
# umbrales hasta 0,95, d4_doble y xgb_e1 se quedaban en el borde (12,4 y 22,4 falsas alarmas / 24 h en su regla más
# estricta) y perdían sin competir. Se amplía la rejilla para que ningún modelo quede en el borde; no se toca el criterio.
REJILLA_EVIDENCIA_S = (0, 2, 4, 8, 12, 20, 30)
REJILLA_UMBRAL_SALTO = tuple(float(u) for u in REJILLA_UMBRAL) + (0.97, 0.98, 0.99, 0.995)
# Umbral RELATIVO (cambiado DESPUÉS de mirar, 2026-12-15): el umbral no se pone sobre la nota, sino sobre su RANGO entre
# todos los clips que ese modelo examina (0,999 = la nota está en el 0,1 % más alto). Motivo: cada grupo de modelos
# (🟡 dev, cada pliegue, el final de 🟢 eval) pone las notas en una escala distinta, y un umbral en notas no se
# traslada: la regla de 🟡 dev de la mezcla d4 + E1, aplicada a los pliegues, sonaba 2,4 veces / 24 h en vez de ~10 y
# avisaba 9 de 71 ausencias (40 con su regla propia). El rango no usa etiquetas, solo cómo reparte las notas el modelo.
REJILLA_UMBRAL_RELATIVO = (0.90, 0.95, 0.97, 0.98, 0.99, 0.993, 0.995, 0.997, 0.998, 0.999, 0.9995, 0.9998, 0.9999)


def seguidos_de(evidencia_s, salto_s=SALTO_S):
    """Clips seguidos por encima del umbral que pide una evidencia de `evidencia_s` segundos (con un clip cada salto_s)."""
    return 1 + int(round(evidencia_s / salto_s))


# Criterio para elegir: con COMO MUCHO 12 falsas alarmas cada 24 horas (una cada dos horas), la regla que más crisis
# detecta. Empate de crisis -> menos falsas alarmas -> menos retraso.
#   - 2026-12-03, antes de mirar: 24 al día (una por hora).
#   - 2026-12-03, CAMBIADO DESPUÉS DE MIRAR (tras F04.08 y F04.10): 12 al día, para compararnos con los papers de TUSZ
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

# ---- Decidir los candidatos en continuo (F04.07.TUSZ, fijado ANTES de mirar, 2026-12-15) ----
# Cada modelo usa su mejor regla de 🟡 dev (≤ MAX_FALSAS_24H, las máximas crisis detectadas): es la que irá a 🟢 eval.
# Para COMPARAR candidatos, cada modelo usa su propia regla elegida en los pliegues con el mismo criterio (≤ 12 falsas
# alarmas / 24 h), y ahí se mira, en cada paciente con ausencias (🟩 absz), qué parte de sus ausencias avisa la alarma.
# Cambiado DESPUÉS de mirar (2026-12-15): al principio se comparaba con la regla de 🟡 dev aplicada tal cual a los
# pliegues, pero los modelos de los pliegues dan cantidades de falsas alarmas muy distintas con ella (5,8 frente a
# 19,6 / 24 h en la pareja de las mezclas) y el que más sonaba "ganaba". Así se compara con las mismas falsas alarmas.
# Un candidato GANA a su base si (Dani, 2026-12-15):
#   - al menos 8 de los 12 pacientes con ausencias quedan IGUAL O MEJOR (con otro número de pacientes, la misma
#     proporción redondeada arriba), y
#   - hay MÁS pacientes que mejoran que pacientes que empeoran.
# Además (Claude, 2026-12-15, antes de mirar): no puede detectar menos crisis en total por pliegues (todas las crisis)
# más de PERDIDA_MAXIMA_TOTAL (2 puntos): ganar en ausencias no vale si se pierden las demás.
# Si no gana, se queda la base (la más sencilla). Las parejas, en orden (cada una deja un ganador):
TIPO_AUSENCIAS = 'absz'

# Con qué se elige la regla de alarma de cada modelo (en 🟡 dev y la propia de los pliegues), siempre con
# ≤ MAX_FALSAS_24H. Cambiado DESPUÉS de mirar (2026-12-15, Dani: "las ausencias son fundamentales"): antes era la
# sensibilidad de todas las crisis juntas, donde mandan las focales (263 de 492 en 🟡 dev); para la mezcla d4 + E1
# eso elegía 12 s de evidencia (1 de 24 ausencias avisadas) por 7 crisis focales más que con 2 s. Ahora cada grupo
# pesa lo mismo: la media de la sensibilidad de focales, generalizadas y ausencias.
CRITERIO_REGLA = 'sensibilidad_equilibrada'
GRUPOS_EQUILIBRIO = ('focal', 'generalizada', 'ausencia')
PACIENTES_IGUAL_O_MEJOR = (8, 12)
PERDIDA_MAXIMA_TOTAL = 0.02
COMPARACIONES_CONTINUO = [   # (clave, candidato, base, qué se mide)
    ('xgboost', 'xgb_e1', 'xgb_e0', 'lo normal del paciente en XGBoost (E1 frente a E0)'),
    ('dcrnn', 'd5_debiles', 'd4_doble', 'las copias débiles en la DCRNN (d5 frente a d4)'),
    ('mezcla', 'mezcla d5_debiles + xgb_e0', 'mezcla d4_doble + xgb_e0', 'las copias débiles dentro de la mezcla'),
    # Añadida DESPUÉS de mirar (2026-12-15): en la primera ejecución con las mismas falsas alarmas, E1 ganó a E0
    # (10 de 12 igual o mejor) y la mezcla debe poder usar el XGBoost que gana. Se compara con la mezcla ganadora de
    # la fila anterior (que fue la de d4) con la misma regla de 8 de 12.
    ('mezcla_xgb', 'mezcla d4_doble + xgb_e1', '<mezcla>', 'lo normal del paciente dentro de la mezcla (XGBoost E1 frente a E0)'),
    ('final', '<mezcla_xgb>', '<dcrnn>', 'la mezcla con XGBoost frente a la DCRNN sola'),   # <clave> = ganador de esa fila
]

# ---- Qué se examina en 🟢 eval (fijado ANTES de abrir eval, Dani, 2026-12-15) ----
# Principal: el modelo final de F04.07.TUSZ (regla_alarma_tusz.json). Su resultado es EL del TFM, salga como salga.
# Secundario: se examina a la vez, con SU regla de 🟡 dev (reglas_de_cada_modelo en regla_alarma_tusz.json), solo a
# título informativo. Si en eval sale mejor se cuenta como hallazgo, pero NO cambia el modelo principal.
# Motivo: en F04.07.TUSZ empataron en ausencias (51 frente a 50 de 95, sumando pliegues y 🟡 dev) y la mezcla con E1
# quedó fuera por −2,3 puntos en el total de crisis.
MODELO_PRINCIPAL_EVAL = 'mezcla d4_doble + xgb_e0'
MODELOS_SECUNDARIOS_EVAL = ('mezcla d4_doble + xgb_e1',)

# ---- Las casi crisis (F04.09-F04.10.TUSZ, fijado ANTES de mirar, Dani y Claude, 2026-12-15) ----
# Si F04.10.TUSZ deja los modelos reentrenados listos para el continuo (eleccion_tusz.json con 'listo'), F04.06.TUSZ
# añade sus notas (xgb_e0_casi y d4_casi) y F04.07.TUSZ compara su mezcla con el modelo final con la MISMA regla de las
# ausencias (≥ 8 de 12 igual o mejor, más que mejoran que empeoran, el total no baja más de 2 puntos). Va la última:
MEZCLA_CASI_CONTINUO = ('d4_casi', 'xgb_e0_casi')
COMPARACION_CASI = ('casi', 'mezcla d4_casi + xgb_e0_casi', '<final>',
                    'las casi crisis (F04.09-F04.10): el principal reentrenado frente al principal')
# Si gana, el principal para 🟢 eval pasa a ser la mezcla reentrenada (sigue siendo "el principal": su resultado es el
# del TFM, salga como salga). Si no gana, no cambia nada. El modelo secundario no cambia en ningún caso.
MODELO_PRINCIPAL_EVAL_SI_GANA_CASI = 'mezcla d4_casi + xgb_e0_casi'
MODELOS_PRINCIPALES_POSIBLES = (MODELO_PRINCIPAL_EVAL, MODELO_PRINCIPAL_EVAL_SI_GANA_CASI)

# ---- Dos vigilantes (F04.11.TUSZ, fijado ANTES de mirar, Dani y Claude, 2026-12-15) ----
# Vigilante A: el modelo final de F04.07.TUSZ (vigila todo). Vigilante B: XGBoost E1 (+ lo normal), el mejor en
# ausencias en continuo (AUC 0,967 en los pliegues, F04.06.TUSZ). Suena la alarma si avisa cualquiera de los dos.
# Ya se probó en diciembre con la rama de ausencias (F03.16): falló porque el general, con su regla fija, se comía casi
# todas las falsas alarmas. Por eso aquí las reglas de los dos se eligen JUNTAS, con ≤ 12 falsas cada 24 h en total.
VIGILANTE_B = 'firma'
# 1.ª prueba (2026-12-16): VIGILANTE_B = 'xgb_e1' -> NO ganó (en los pliegues, su mejor regla era dejar a B apagado).
# 2.ª prueba (2026-12-16, fijada ANTES de mirar, tras F00.02.TUSZ): B = la firma de punta-onda (sin modelo), la que
# F00.02.TUSZ dio como mejor (energía + pico + sincronía), probando de 2 a 6 s seguidos.
FIRMA_B = 'energia_pico_sinc'
DURACIONES_FIRMA_B_S = (2, 3, 4, 5, 6)
# Las reglas: las de F04.07.TUSZ para A (REJILLA_UMBRAL_RELATIVO × REJILLA_EVIDENCIA_S) y estas, más cortas, para B;
# la fusión es la misma para A, para B y para juntar sus alarmas (REJILLA_FUSION_S).
REJILLA_UMBRAL_B = (0.995, 0.997, 0.998, 0.999, 0.9995, 0.9998, 0.9999)
REJILLA_EVIDENCIA_B_S = (0, 2, 4, 8)
# Gana (en los pliegues, cada uno con su regla propia) si, frente al vigilante A solo:
#   1) en las ausencias, ≥ 8 de 12 pacientes igual o mejor y más que mejoran que empeoran (PACIENTES_IGUAL_O_MEJOR);
#   2) el total de crisis avisadas no baja más de 2 puntos (PERDIDA_MAXIMA_TOTAL);
#   3) las crisis que NO son ausencias no bajan más de 2 puntos (lo que falló en diciembre: 0 de 20 otras crisis).
PERDIDA_MAXIMA_OTRAS = 0.02
# Si gana, el principal para 🟢 eval pasa a ser "los dos vigilantes" con sus reglas de 🟡 dev.

# ---- Firma de punta-onda (F00.02.TUSZ, medir antes de construir; fijado ANTES de mirar, 2026-12-16) ----
# Una ausencia es un ritmo de punta-onda de ~3 Hz en todos los canales a la vez. Se mide segundo a segundo, sin modelo:
FIRMA_BANDA_HZ = (2, 4)            # la banda de la punta-onda
FIRMA_ESPECTRO_HZ = (1, 20)        # dónde se busca el pico del espectro de cada canal
FIRMA_VENTANA_FONDO_S = 60         # "lo normal" de esa persona: la mediana del minuto de antes y el de después
FIRMA_RAZON_FONDO = 10             # energía 2-4 Hz al menos 10 veces su mediana (la regla de las descargas dudosas)
FIRMA_FRACCION_CANALES = 0.5       # ...en al menos la mitad de los canales con señal
FIRMA_PERCENTIL_SINCRONIA = 95     # sincronía alta = en el 5 % más alto de todos los segundos del examen (sin etiquetas)
# Las tres firmas, de menos a más exigente (cada una incluye a la anterior):
#   'energia'            -> energía 2-4 Hz alta en ≥ la mitad de los canales (la regla de las descargas dudosas)
#   'energia_pico'       -> además, el pico del espectro (1-20 Hz) cae en 2-4 Hz en ≥ la mitad de los canales
#   'energia_pico_sinc'  -> además, las ondas de 2-4 Hz de todos los canales van a la vez (sincronía en el 5 % más alto)
FIRMAS = ('energia', 'energia_pico', 'energia_pico_sinc')
FIRMA_DURACIONES_S = (2, 3, 4, 5, 6, 8)   # cuántos segundos seguidos con la firma hacen un "evento"
# ¿Merece la pena construir el vigilante B con la firma? Sí, si alguna firma y duración, en el examen por pliegues,
# ve al menos la mitad de las 71 ausencias (≥ 36) con como mucho 4 eventos cada 24 h fuera de las crisis.
FIRMA_MIN_AUSENCIAS = 0.5
FIRMA_MAX_EVENTOS_24H = 4


# ---- Listón robusto (F04.13.TUSZ; decidido por Dani el 2026-12-16 DESPUÉS de ver 🟢 eval dos veces; fijado ANTES de
# ejecutar F04.13.TUSZ) ----
# Lo que se vio en 🟢 eval (segunda y tercera apertura): el listón de A ("la nota en el 0,7 % más alto") no se traslada.
# En eval los clips normales pasan el listón 20 veces menos que en dev (0,018 % frente a 0,37 %) y XGBoost E0 empeora
# (AUC en continuo 0,884 -> 0,836) mientras la DCRNN aguanta (0,927 -> 0,932). Se prueban, SOLO con 🔵 train + 🟡 dev:
#   1) PESOS: cuánto pesa la DCRNN en la nota de A (media de rangos): 1/2 (el actual), 2/3 y 1 (la DCRNN sola).
#   2) ESCALA del listón: 'examen' (el actual: rango de la nota dentro del examen) o 'sesion' (nuevo): la nota de cada
#      modelo en logit, menos la mediana de SU sesión y dividida por su rango intercuartílico (lo normal de esa grabación
#      con ese aparato); luego la mezcla con los pesos y su rango frente a lo mismo en 🟡 dev (escala fija).
#      La mediana y el rango intercuartílico casi no cambian con las crisis mientras sean menos de 1/4 de la sesión.
#      Usa la sesión entera (no causal): vale para examinar grabaciones; se declara.
# B (la firma) no cambia. Cada candidato elige su pareja de reglas en 🟡 dev como F04.11.TUSZ (≤ 12 / 24 h, sensibilidad
# equilibrada) y se juzga en los pliegues CON ESA REGLA TAL CUAL (es lo que va a 🟢 eval).
LISTON_PESOS_DCRNN = (0.5, 2 / 3, 1.0)
LISTON_ESCALAS = ('examen', 'sesion')
LISTON_EPS = 1e-4                    # para el logit: las notas se recortan a [eps, 1 - eps]
LISTON_MIN_CLIPS_SESION = 150        # con menos clips (5 min a 2 s) se usa lo normal del paciente; si tampoco, el examen
# La decisión (fijada antes de mirar):
#   válido si, en los pliegues con la regla de dev tal cual: (a) ≤ 12 falsas / 24 h en total y (b) en CADA pliegue
#   (otro modelo, otros pacientes) las falsas / 24 h están entre 1/3 y 3 veces las de 🟡 dev (el listón se traslada).
#   Entre los válidos gana el de más sensibilidad equilibrada en los pliegues. Sustituye al actual (pesos 1/2, 'examen')
#   solo si le saca al menos 2 puntos de sensibilidad equilibrada, no pierde más de 2 puntos en el total de crisis y no
#   avisa menos de (ausencias del actual - 2) de las 71 ausencias. Si el actual no es válido, gana el mejor válido.
LISTON_FACTOR_PLIEGUE = 3.0
LISTON_MEJORA_MINIMA = 0.02
LISTON_PERDIDA_TOTAL = 0.02
LISTON_PERDIDA_AUSENCIAS = 2

