"""
Parámetros del examen final de 🏥 TUSZ (F04.12.TUSZ): todo se fija AQUÍ, antes de abrir 🟢 eval.

Motivo para cambiar: que cambien los papeles de los detectores o lo que se mide en el examen final.

⚠️ Una vez abierto 🟢 eval (EXAMEN_FINAL = True en el notebook), cambiar algo de aquí convierte el examen final en un
examen más de prueba: papeles.py lo detecta y para.
"""

CARPETA = '12_examen_final'

# Partición del examen final y carpeta donde se guardan sus clips en continuo (la de F04.06.TUSZ: clips/eval/, al lado de
# clips/dev/, sin pisar nada de 🟡 dev).
PARTICION = 'eval'
CARPETA_CLIPS_CONTINUO = '06_continuo'

# ---- Los papeles (decididos el 2026-12-06, antes de abrir 🟢 eval) ----
#   oficial -> el detector GENERAL: mezcla DCRNN + XGBoost reentrenados con casi crisis (F04.10.TUSZ) y la cadena de
#              alarmas de F04.08.TUSZ (artefactos + retroalimentación). Es la nota del TFM, salga lo que salga.
#   extra   -> el detector POR PACIENTE (F04.11.TUSZ, receta p3: red y XGBoost afinados con sus sesiones pasadas),
#              añadido después de mirar 🟡 dev. Solo en los pacientes de 🟢 eval con sesiones de examen. No sustituye a
#              la oficial aunque salga mejor.
#   referencias -> los modelos de la escalera con su regla de F04.07.TUSZ (sin cadena): para ver qué aporta cada paso.
PAPEL_OFICIAL = 'general'
PAPEL_EXTRA = 'por_paciente'
MODELOS_CLIPS = ('XGBoost', 'GRU', 'DCRNN', 'mezcla DCRNN + XGBoost',
                 'XGBoost + casi', 'DCRNN + casi', 'mezcla + casi (oficial)')
MODELO_OFICIAL_CLIPS = 'mezcla + casi (oficial)'
REFERENCIAS_CONTINUO = ('XGBoost', 'GRU', 'DCRNN', 'mezcla DCRNN + XGBoost')

# El examen extra "dejar fuera una sesión" (F04.11.TUSZ §8) no se repite en 🟢 eval: era optimista (usa el futuro) y
# solo se miró como complemento. La cifra del detector por paciente es la de examen hacia delante.
HACER_DEJAR_FUERA = False


# ---- Segunda apertura de 🟢 eval (F04.12.TUSZ rehecho; fijado ANTES de abrir, Dani y Claude, 2026-12-16) ----
# 🟢 eval ya se abrió una vez (2026-12-06, el detector antiguo: 197 de 360 crisis, 17,4 falsas / 24 h, 0 de 49
# ausencias). Esta es la SEGUNDA apertura y se cuenta como tal en la memoria: "re-examen, con un diseño influido por
# 🟢 eval". Se guarda en otra carpeta y con otros papeles: lo de la primera no se toca.
CARPETA_SEGUNDA = '12_examen_final_2'
#   principal    -> los dos vigilantes de F04.11.TUSZ (A = el modelo final de F04.07.TUSZ; B = la firma de punta-onda
#                   de F00.02.TUSZ), con su pareja de reglas de 🟡 dev. Es la nota del TFM, salga como salga.
#   informativos -> se examinan a la vez y NO cambian el principal aunque salgan mejor:
#       'solo A'                el modelo final de F04.07.TUSZ con su regla de 🟡 dev (el principal hasta F04.11.TUSZ)
#       secundario              continuo/parametros.MODELOS_SECUNDARIOS_EVAL con su regla de 🟡 dev (F04.07.TUSZ)
#       'con retroalimentación' el escenario con app de F04.08.TUSZ (A con retroalimentación, su regla de 🟡 dev)
PRINCIPAL_SEGUNDA = 'dos vigilantes'
# Los modelos aprenden con 🔵 train + 🟡 dev (conjuntos.EXAMENES_OFICIALES['eval'], como se dejó escrito en F04.07 y
# F04.08.TUSZ). Con el umbral relativo, la regla de 🟡 dev no depende de la escala de notas de cada modelo (igual que
# de 🟡 dev a los pliegues). XGBoost: misma receta y semilla. DCRNN d4_doble: mismas recetas, 3 semillas.
EXAMEN_MODELOS = 'eval'
# La firma: el umbral de sincronía es el percentil 95 de los segundos de 🟢 eval, como en cada examen de F00.02.TUSZ
# (no usa etiquetas). La mezcla y el rango de A, también con las notas de 🟢 eval (como en F04.07 y F04.11.TUSZ).
# Lo que se da, además de la regla de ≤ 12 (descriptivo, reglas de 🟡 dev elegidas igual con ≤ 6 y ≤ 24):
LIMITES_FALSAS_EVAL = (6, 12, 24)
CORTES_DURACION_S = (10, 30)                # menos de 10 s, de 10 a 30 s y más de 30 s
SEPARACION_EPISODIO_S = 60                  # ausencias seguidas a menos de 60 s = un episodio
PACIENTE_VISTO = 'aaaaafcf'                 # "un caso visto": sus ausencias se dan aparte, sin intervalo
FIRMA_DUDOSA, DURACION_DUDOSA_S = 'energia', 3   # descarga dudosa: la regla de F02.06.TUSZ (energía de 2-4 Hz) ≥ 3 s


# ---- Tercera apertura (Dani, 2026-12-16, DESPUÉS de ver la segunda) ----
# En la segunda, el umbral relativo (rango de la nota DENTRO de 🟢 eval) quedó demasiado alto: en 🟢 eval el 5,3 % del
# tiempo es crisis (🟡 dev 1,7 %, pliegues 3,1 %), así que "el 0,7 % más alto" lo llenan las propias crisis y la regla
# da 2,1 falsas / 24 h en vez de ~11. Arreglo: medir el rango contra las notas de 🟡 dev (escala fija), con los MISMOS
# modelos de 🟡 dev (aprendieron solo con 🔵 train), para que la escala sea exactamente la de 🟡 dev. La sincronía de la
# firma, igual: su umbral de 🟡 dev. Las reglas no cambian. Se cuenta como TERCERA apertura, decidida después de mirar.
# Para repetir la segunda: ESCALA_UMBRAL = 'examen'.
ESCALA_UMBRAL = 'dev'
CARPETA_TERCERA = '12_examen_final_3'


# ---- Cuarta y ÚLTIMA apertura (F04.21.TUSZ; Dani y Claude, 2026-12-18, fijado ANTES de abrir) ----
# La versión definitiva: red con calma (F04.19.TUSZ) + XGBoost con ritmo (F04.18.TUSZ) + firma de punta-onda.
# Se examinan LOS MISMOS 5 detectores de los pliegues, con los mismos modelos, la misma escala y la regla de su turno:
# nada se entrena de nuevo ni se vuelve a elegir. Cada uno recorre todo 🟢 eval y la nota es la MEDIA de los cinco.
# Por qué no un modelo nuevo con 🔵 train + 🟡 dev: tendría otra escala de notas y no se sabría dónde poner el listón sin
# mirar 🟢 eval (lo que falló en la segunda apertura).
CARPETA_CUARTA = '21_examen_final'
# principal -> 'sin marcas': el detector solo, sin ayuda de nadie. Es la nota del TFM, salga como salga.
# Los otros dos usos dependen de una persona SIMULADA: se dan al lado, siempre con ese nombre, y no la sustituyen.
USO_PRINCIPAL = 'sin marcas'
USOS_CUARTA = ('sin marcas', 'con repaso', 'repaso completo')
SEMILLAS_REPASO = {'sin marcas': (0,), 'con repaso': (0, 1, 2), 'repaso completo': (0,)}      # las de F04.19.TUSZ
VECES_INTERVALO = 4000                      # sorteos de pacientes para el intervalo del 95 %
# Cómo se leerá (definitivo.lectura): falsas ≤ MAX_FALSAS (12), y los episodios avisados de los pliegues dentro del
# intervalo de 🟢 eval = "se confirma"; intervalo entero por debajo = "peor"; entero por encima = "mejor".
