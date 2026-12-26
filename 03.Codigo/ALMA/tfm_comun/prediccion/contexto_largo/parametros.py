"""
Parámetros del contexto largo (F03.13.CHB), fijados el 2026-12-22 ANTES de ver ningún resultado de este notebook.

Motivo para cambiar: que cambien las ventanas, las versiones que se comparan o cuándo se acepta una.
"""

from tfm_comun.linea_base.parametros import BANDAS_CLIP_HZ

CARPETA = '13_contexto_largo'
ESQUEMA = 'deja_una_fuera'

# ---- Las ventanas hacia atrás (minutos que ACABAN antes de que empiece el clip) ----
CORTA_MIN = 10          # "lo de ahora mismo"
LARGA_MIN = 30          # "la última media hora": lo mismo que dura el ⏳
NORMAL_MIN = 60         # "lo normal del niño": la mediana de la última hora
VENTANAS_MIN = (CORTA_MIN, LARGA_MIN, NORMAL_MIN)

# ---- Franja entre examen y estudio ----
# Un clip de estudio que empieza poco después del examen llevaría en su contexto minutos del examen. Se quitan los que
# empiezan a menos de la ventana más larga. (F02.03.CHB ya dejaba 30 min; aquí hace falta más.)
GUARDA_MIN = NORMAL_MIN

# ---- Las versiones ----
VERSIONES = {
    'A': 'A · solo el minuto actual (la de hoy)',
    'B': 'B · + los últimos 10 y 30 min',
    'C': 'C · + lo normal del niño (última hora)',
    'D': 'D · todo: contexto, lo normal y sueño',
}
BASE = 'A'
REFERENCIA = 'A0'       # la A con todo el estudio, sin quitar nada: tiene que dar lo de F03.00.CHB y F03.02.CHB
NOMBRE_REFERENCIA = 'A0 · como A, con todo el estudio'

# ---- Los controles: modelos que NO ven el EEG del minuto actual ----
CONTROLES = {
    'historia': '📼 solo cuántos minutos de historia hay',
    'hora': '🌙 solo la hora del día',
    'crisis_anterior': '⚡ solo cuánto hace de la última crisis',
    'sueno': '😴 solo las medidas de sueño',
    'tonto': '🃏 los cuatro juntos (el modelo tonto)',
}
CRISIS_CERCA_H = 2      # una crisis tiene "otra cerca" si su ⏳ empieza a menos de 2 h del final de otra
SIN_CRISIS_ANTERIOR_H = 48   # valor cuando no hay ninguna crisis grabada antes

# ---- Cómo se lee ----
TROZO_S = 3600          # los EDF largos (hasta 4 h) se leen de hora en hora para no llenar la memoria
MINUTO_S = 60
BANDAS = list(BANDAS_CLIP_HZ)          # delta, theta, alfa, beta, gamma: las de la línea base
CANALES_HUSOS = ['F3-C3', 'C3-P3', 'F4-C4', 'C4-P4']   # los husos del sueño se ven mejor en el centro
HUSOS_HZ, COMPARAR_HUSOS_HZ = (12, 16), (20, 30)       # cuánto sobresalen los husos de los ritmos más rápidos
FORMATO = 'minutos_v1'  # si cambia lo que se mide de cada minuto, hay que volver a leer los EDF

# ---- Puntas: SOLO se guardan, para el siguiente notebook. Aquí no las ve ningún modelo ----
PUNTA_VECES = 6         # una punta sobresale al menos 6 veces de lo normal de ese canal en ese minuto
PUNTA_MIN_UV = 40       # y mide al menos 40 µV
PUNTA_SEPARACION_S = 0.2

# ---- El listón: el de F03.00.CHB (pruebas_entrada/parametros.py), con dos condiciones más para fiarse ----
#   fiable 1) sin las crisis con otra cerca, la AUC por ronda tampoco empeora
#   fiable 2) la AUC mediana supera a la del modelo tonto
