"""
Parámetros de la rama de las ausencias (F03.14.TUSZ): todo se fija AQUÍ, antes de entrenar nada.

Motivo para cambiar: que cambie la duración o el salto de los clips, un margen o cuánta señal se coge.

En sencillo:
    - Una 🟩 absz (🔹) dura unos 6 s de mediana (la más corta, 2,4 s). En un clip de 12 s, la mitad o más es relleno o
      señal normal: la crisis se diluye. Con clips de 4 s, casi todo el clip es la crisis.
    - Los clips se solapan a la mitad (salto de 2 s): así toda ausencia de 2 s o más cae, por lo menos, en un clip con
      la mitad de su duración dentro.
    - El margen corto (60 s) deja 💤 interictal de los propios pacientes con ausencias, que tienen rachas de muchas
      crisis seguidas. Con 5 min (el de F02.01.TUSZ) a varios no les quedaría casi nada, y el modelo aprendería a
      distinguir "paciente con ausencias frente a otros pacientes" en vez de la crisis.

Referencias: la síntesis del estado del arte recomienda ventanas de 1-5 s para las ausencias (Albaqami 2022, Fan 2024
con clips de 5 s, Albaqami 2023 con 2 s). La entrada es la de todo el TFM: log-FFT de cada segundo (Tang 2022).
"""

TIPO_AUSENCIA = 'absz'           # el tipo de crisis de esta rama

# ---- Los clips ----
CLIP_S = 4                       # duración de un clip (s): 4 pasos de 1 s (log-FFT de cada segundo, como F02.05)
SALTO_S = 2                      # cada cuánto empieza un clip (s): solape de la mitad
FRACCION_CRISIS = 0.5            # un clip es de una crisis si al menos la mitad de él (2 s) cae dentro de ella

# ---- Los márgenes ----
MARGEN_AUSENCIAS_S = 60          # 💤 interictal de los pacientes con ausencias: a más de 60 s de cualquier crisis
MARGENES_PRUEBA_S = (0, 30, 60, 120, 300)   # los que se cuentan en §4, para ver cuánto 💤 queda con cada uno
MARGEN_OTROS_S = 300             # 💤 de los otros pacientes: el de F02.01.TUSZ (5 min), que es de donde sale su señal
DESCARTE_INICIO_S = 10           # los primeros 10 s de cada EDF no valen (arranque del filtro causal, como F02.02)
DURACION_MINIMA_CRISIS_S = 2     # como F02.01.TUSZ: las crisis más cortas no se usan (pero sí cuentan para el margen)

# ---- Los otros pacientes (los que no tienen ninguna ausencia) ----
# Aportan solo negativos: sus ⚡ otras crisis (todas) y una muestra de su 💤 interictal. Toda su señal no hace falta
# (son cientos de horas) y desequilibraría mucho las clases. 10 min por paciente: unas 300 piezas de 2 s de salto.
MINUTOS_INTERICTAL_OTROS = 10
PIEZA_OTROS_S = 60               # el 💤 se elige en piezas de 1 min al azar (como F02.03.TUSZ)

# ---- Auditoría de atajos (F03.14.TUSZ §9) ----
# Fuerza de un atajo = AUROC de una variable sola (sin mirar el EEG) para separar ausencia de lo demás.
# 0,5 = no dice nada. Por encima de 0,6 conviene vigilarla; por encima de 0,7, el modelo podría aprender de ella.
ATAJO_VIGILAR = 0.60
ATAJO_PELIGRO = 0.70
BANDAS_NUMERICAS = 5             # las variables numéricas se parten en 5 franjas (como F02.04.TUSZ, "por franjas")

SEMILLA_AUSENCIAS = 42

# ---- Línea base (F03.15.TUSZ): todo fijado ANTES de entrenar ----
# Pesos por GRUPOS: la mitad del peso es 🟩 ausencia y la otra mitad se reparte a partes iguales entre los tres grupos
# de negativos. Así ni las ⚡ otras crisis (decenas de miles de clips) ni el 💤 de los demás ahogan al 💤 de los propios
# pacientes con ausencias, que es el negativo más difícil (misma persona, mismo equipo). Dentro de cada grupo, cada
# paciente pesa lo mismo (como F02.06.TUSZ): un paciente con 88 clips de ausencia no acapara el aprendizaje.
PESO_GRUPOS = {'ausencia': 1 / 2, 'interictal_propio': 1 / 6, 'otra_crisis': 1 / 6, 'interictal_otros': 1 / 6}

# Los clips marcados en F03.14.TUSZ (algún valor > 1.000 µV o señal plana) no se usan para aprender; sí se examinan.
QUITAR_MARCADOS_ENTRENO = True

# XGBoost con ajustes fijos y prudentes (solo hay ~380 clips de ausencia: no hay de sobra para buscar ajustes)
AJUSTES_XGBOOST_AUSENCIAS = {'max_depth': 3, 'n_estimators': 300, 'learning_rate': 0.05}

# Normalizaciones de las medidas (linea_base/medidas_clip.py). Regla fijada antes de mirar: gana la de más AUROC
# frente al 💤 de los mismos pacientes; si la diferencia es menor de 0,01, 'ninguna' (la más sencilla).
NORMALIZACIONES_AUSENCIAS = ('ninguna', 'clip')
EMPATE_NORMALIZACION = 0.01

# Para contar ausencias detectadas, el umbral se pone donde el 💤 de los mismos pacientes queda por debajo el 95 % de
# las veces (especificidad del 95 %). Es una medida para COMPARAR detectores en igualdad, no la regla de alarma
# (esa se elige en el examen en continuo, F03.16.TUSZ).
ESPECIFICIDAD_COMPARACION = 0.99      # (2026-12-08, después de mirar: antes 0,95) la de la tabla por paciente

# Control del montaje: si la AUROC frente a negativos del MISMO montaje cae más de esto frente a la de todos, aviso
CAIDA_MONTAJE_AVISO = 0.05

# ---- Descargas dudosas: posible punta-onda SIN ANOTAR en el 💤 (añadido 2026-12-08, DESPUÉS DE MIRAR F03.15.TUSZ) ----
# En F03.15.TUSZ casi todas las "falsas alarmas" fuertes salieron en ficheros sin ninguna crisis anotada
# (aaaaaazz_s002_t001, aaaaadyf_s001_t001...), en brotes de 6-10 s de punta-onda a ~3 Hz en todos los canales: con
# toda probabilidad, ausencias o descargas que nadie anotó. Sin un neurólogo que lo confirme, no se usan ni como
# ausencia ni como 💤: los clips 💤 que tocan una de estas descargas se marcan como 'dudoso' y se quitan de aprender
# y de las cifras principales (se da siempre también la cifra con ellos).
# La regla mira SOLO la señal (nunca el modelo), igual para todos los pacientes:
#   un SEGUNDO es sospechoso si la potencia de 2-4 Hz es al menos RAZON_FONDO veces la mediana del minuto de alrededor
#   (VENTANA_FONDO_S antes y después) en al menos FRACCION_CANALES de los canales con señal; una DESCARGA son al menos
#   MIN_DURACION_DUDOSO_S segundos sospechosos seguidos.
# Calibrada con la señal de 🔵 train + 🟡 dev de los pacientes con ausencias (sin 🟢 eval ni el modelo): marca el 97 %
# de las ausencias anotadas y el 1,7 % del 💤, casi todo en los ficheros de arriba. Se probaron razón 5/10/20 y
# canales 50 %/75 %; se eligió la combinación más estricta que seguía marcando ≥ 95 % de las ausencias anotadas.
BANDA_PUNTA_ONDA_HZ = (2, 4)
VENTANA_FONDO_S = 60
RAZON_FONDO = 10
FRACCION_CANALES = 0.5
MIN_DURACION_DUDOSO_S = 2

# Especificidades con las que se comparan los detectores (F03.15.TUSZ). Al principio solo 0,95; tras ver que con 0,95
# los dos detectores salían casi iguales y que el orden cambiaba con listones más exigentes, se dan las tres
# (DESPUÉS DE MIRAR, 2026-12-08). La tabla por paciente usa la del medio.
ESPECIFICIDADES_COMPARACION = (0.95, 0.99, 0.999)
