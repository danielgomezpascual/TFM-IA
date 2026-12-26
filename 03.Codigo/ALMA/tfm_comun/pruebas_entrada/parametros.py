"""
Parámetros de las pruebas de la entrada (F03.00.CHB, F04.00.TUSZ y F05.00.TUSZ), fijados ANTES de mirar.

Motivo para cambiar: que cambien las recetas que se comparan, cómo se leen los EDF o los listones de cada fase.

La pregunta, en sencillo: ¿el modelo funcionaría mejor si viera MÁS de la señal? Hoy ve 16 canales y hasta 40 Hz,
porque la limpieza (F02.02) filtra a 0,5-40 Hz y el adaptador (F02.05) se queda con los 16 canales comunes a los dos
corpus. Aquí se vuelve a leer el EDF y se prueba lo mismo con más canales, más frecuencias o las dos cosas.

Cuatro recetas (2 × 2), para saber qué aporta cada cambio por separado:

                       hasta 40 Hz        hasta 100 Hz
    16 canales           A (la de hoy)      B
    todos los canales    C                  D

    'todos': 🧒 CHB-MIT = los 16 + FZ-CZ y CZ-PZ (18, la "doble banana" que usan Gao 2022 y Zheng 2025);
             🏥 TUSZ = los 22 del montaje TCP (los 16 + la cadena central A1-T3 ... T4-A2).
    Hasta 100 Hz y no 128: muchos EDF de TUSZ van a 250 Hz (solo llegan a 125 Hz) y en 120 Hz está el segundo
    armónico de la red eléctrica (60 Hz en EE. UU.).

Además, 'A0' = las medidas de los clips que ya dejó el adaptador (F02.05). A0 y A son la MISMA receta: A0 sale del
adaptador y A de volver a leer el EDF. Si dan lo mismo, la lectura es correcta y B, C y D se comparan con A sin trampa.
"""

# ---- Las recetas ----
RECETAS = {
    'A': {'canales': 'comunes', 'banda': 'estrecha', 'nombre': 'A · 16 canales · hasta 40 Hz (la de hoy)'},
    'B': {'canales': 'comunes', 'banda': 'ancha', 'nombre': 'B · 16 canales · hasta 100 Hz'},
    'C': {'canales': 'todos', 'banda': 'estrecha', 'nombre': 'C · todos los canales · hasta 40 Hz'},
    'D': {'canales': 'todos', 'banda': 'ancha', 'nombre': 'D · todos los canales · hasta 100 Hz'},
}
RECETA_BASE = 'A'                 # con la que se comparan las demás
ADAPTADOR = 'A0'                  # las medidas de los clips del adaptador (F02.05): la comprobación de la lectura
NOMBRE_ADAPTADOR = 'A0 · los clips del adaptador (F02.05)'
ORDEN_SENCILLEZ = ['B', 'C', 'D']  # si dos recetas ganan casi igual, se elige la que cambia menos cosas
EMPATE_RECETAS = 0.01             # "casi igual": su mejora se queda a menos de esto de la mejor

# ---- Las dos bandas del filtro (Butterworth de orden 4, causal, como F02.02) ----
#   'estrecha': el filtro de F02.02 (senal/filtrado.py): 0,5-40 Hz + muesca en 60 Hz
#   'ancha':    el filtro de F05.04.TUSZ (clasificacion/clip_ancho.py): 0,5-100 Hz + muescas en 60 y 120 Hz
BANDAS_FILTRO_HZ = {'estrecha': (0.5, 40), 'ancha': (0.5, 100)}

# ---- Qué se mide de cada clip (como la línea base, linea_base/medidas_clip.py) ----
# Para cada banda y canal: 'nivel' (media a lo largo del clip) y 'variacion' (cuánto sube y baja de un segundo a
# otro), con la FFT de cada segundo en log10. Las 5 primeras son las de la línea base (1-40 Hz); con la banda ancha se
# añaden dos (sin 58-61 Hz, donde está la muesca de la red eléctrica).
BANDAS_MEDIDAS_HZ = {
    'delta': (1, 4), 'theta': (4, 8), 'alfa': (8, 13), 'beta': (13, 30), 'gamma': (30, 41),
    'gamma_alta': (41, 58), 'muy_rapida': (62, 101),
}
BANDAS_DE = {'estrecha': ['delta', 'theta', 'alfa', 'beta', 'gamma'],
             'ancha': ['delta', 'theta', 'alfa', 'beta', 'gamma', 'gamma_alta', 'muy_rapida']}
MEDIDAS = ('nivel', 'variacion')

# ---- Los canales que se añaden en 🧒 CHB-MIT con 'todos' ----
CANALES_EXTRA_CHBMIT = ['FZ-CZ', 'CZ-PZ']

# ---- Cómo se leen los EDF ----
CALENTAR_S = 10            # se leen 10 s antes del primer clip para que el filtro arranque "caliente" (como F02.02)
JUNTAR_SI_HUECO_S = 60     # dos clips del mismo EDF separados menos de esto se leen de una vez (un solo bloque)
MAX_BLOQUE_S = 3700        # un bloque nunca pasa de ~1 h (para no llenar la memoria)
BLOQUES_POR_PARTE = 100    # cada 100 bloques se guarda una parte en disco: si se corta, sigue por donde iba

SEMILLA = 42

# ---- F03.00.CHB · predicción (🧒 CHB-MIT) ----
CARPETA_PREDICCION = '00_entrada'
ESQUEMA_PREDICCION = 'deja_una_fuera'     # el principal de la Fase 3 (F02.03.CHB)
# Listón (una receta gana a A si cumple UNO de los dos):
#   1) sube la AUC por niño: mediana de las diferencias ≥ 0,03 y Wilcoxon niño a niño con p corregida < 0,05
#   2) baja las falsas alarmas: FA/h global al menos un 25 % menos, sin perder más de 5 puntos de crisis avisadas
SUBIDA_AUC_PREDICCION = 0.03
BAJADA_FA_PREDICCION = 0.25
PERDIDA_SENSIBILIDAD_MAXIMA = 0.05
ALFA = 0.05                               # con Bonferroni: se divide por las recetas que se comparan (3)

# ---- F04.00.TUSZ · detección (🏥 TUSZ) ----
CARPETA_DETECCION = '00_entrada'
MAX_CALMA_POR_PACIENTE = 300   # 💤 por paciente (sorteo con SEMILLA, el mismo para todas las recetas): para ir rápido.
                               # Los ⚡ entran todos. None = todo el 💤 (bastante más lento)
AJUSTES_XGBOOST_DETECCION = {'max_depth': 4, 'n_estimators': 400, 'learning_rate': 0.05}   # de la rejilla de F04.02
ESPECIFICIDAD_PUNTO = 0.99     # el punto de trabajo para comparar: el umbral que deja pasar el 1 % de los clips 💤
TIPO_AUSENCIAS = 'absz'
VECES_INTERVALO = 500          # sorteos de pacientes para el intervalo de las diferencias
# Listón: una receta gana a A si el intervalo (95 %) de la diferencia de AUC queda entero por encima de 0, sube al
# menos 0,005 y la AUC de las ausencias no baja más de 0,01 (en el TFM las ausencias no pueden quedar atrás)
SUBIDA_AUC_DETECCION = 0.005
BAJADA_MAXIMA_AUSENCIAS = 0.01

# ---- F05.00.TUSZ · clasificación (🏥 TUSZ) ----
CARPETA_CLASIFICACION = '00_entrada'
# Listón: una receta gana a A si el intervalo (95 %) de la diferencia de F1 macro queda entero por encima de 0
CIFRA_CLASIFICACION = 'F1 macro'

# ---- ¿La lectura reproduce el adaptador? (A frente a A0) ----
# Si A y A0 se separan más de esto, la lectura del EDF no es exactamente la de F02.02 + F02.05: las recetas siguen
# siendo comparables entre sí (todas se leen igual), pero hay que contarlo.
TOLERANCIA_LECTURA = {'prediccion': 0.02, 'deteccion': 0.005, 'clasificacion': 0.02}
