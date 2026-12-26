"""
Parámetros del notebook del neurólogo (F03.14.CHB), fijados el 2026-12-22 ANTES de ver ningún resultado de predicción.

Motivo para cambiar: que cambie qué se cuenta como punta, cómo se busca la zona de inicio o qué versiones se comparan.

Los números de las puntas se ajustaron MIRANDO la señal de cinco EDF (chb01_03, chb01_05, chb05_06, chb08_02 y chb14_03), para
que no contara músculo ni parpadeos. No se miró si ayudaban a predecir.
"""

CARPETA = '14_neurologo'
ESQUEMA = 'deja_una_fuera'

# ---- Qué es una punta (puntas.py) ----
BANDA_HZ = (8, 35)          # donde más se nota lo picudo
VECES = 6                   # sobresale 6 veces de lo normal de ese canal en ese minuto
MIN_UV_RAPIDA = 25          # ... y al menos 25 µV en esa banda
MIN_UV = 60                 # y mide al menos 60 µV de abajo arriba en la señal normal
MAX_ANCHO_S = 0.035         # anchura máxima a media altura (en la banda rápida)
SUELTA_S = 0.5              # a medio segundo a cada lado...
MISMA_PUNTA_S = 0.05        # (sin contar la propia punta)
PARECIDA = 0.4              # ... como mucho MAX_PARECIDAS picos de al menos el 40 % de su altura
MAX_PARECIDAS = 1
A_LA_VEZ_S = 0.04           # dos canales la ven "a la vez" si se llevan menos de 40 ms
MAX_CANALES = 10            # en más de 10 de los 16 canales a la vez: movimiento
SALTO_UV = 300              # un solo electrodo con más de 300 µV: electrodo suelto
MUSCULO_HZ = 28
MUSCULO_VECES = 2.5
FORMATO = 'puntas_v1'       # si cambia algo de arriba, hay que volver a leer los EDF

# ---- La zona donde empiezan las crisis de cada niño (foco.py) ----
ANTES_S = (60, 10)          # lo normal: de 60 a 10 s antes de la crisis
INICIO_S = 10               # el inicio: sus primeros 10 s (o lo que dure, si dura menos)
BANDA_FOCO_HZ = (4, 30)     # sin lo más lento (movimiento) ni lo más rápido (músculo)
CANALES_FOCO = 3            # la zona son los 3 canales que más suben

# ---- Las ventanas hacia atrás ----
CORTA_MIN, NORMAL_MIN = 10, 60       # "ahora" y "lo normal del niño" (como en F03.13.CHB)

# ---- Las versiones: MUY pocas medidas nuevas (F03.13.CHB enseñó que con muchas se memoriza) ----
MEDIDAS = {
    'puntas': 'puntas por minuto, últimos 10 min',
    'puntas_cambio': 'esas puntas frente a su última hora',
    'puntas_zona': 'puntas en la zona de inicio, últimos 10 min',
    'puntas_zona_resto': 'puntas en la zona de inicio frente al resto',
    'lento_zona': 'lentitud de la zona de inicio, últimos 10 min',
    'lento_zona_espejo': 'lentitud de la zona frente a la misma del otro lado',
}
VERSIONES = {
    'A': 'A · solo el minuto actual (la de hoy)',
    'B': 'B · + puntas (2 medidas)',
    'C': 'C · + puntas y zona de inicio (6 medidas)',
    'N': 'N · solo las 6 del neurólogo',
}
BASE = 'A'
CONTROL_ZONA = 'C_otra_zona'         # C, pero con los 3 canales donde MENOS empiezan sus crisis
NOMBRE_CONTROL_ZONA = '🎯 C con la zona equivocada'
