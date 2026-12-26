"""
Parámetros de la prueba con la red de Truong 2018 (F03.15.CHB), fijados ANTES de mirar (2026-12-22).

Motivo para cambiar: que cambie la red, cómo aprende, los modelos que se comparan o las formas de medir.

Los valores de la entrada, la red y el entrenamiento son los de su código publicado, salvo lo marcado con (*).
"""

CARPETA = '15_red_truong'
ESQUEMA = 'deja_una_fuera'

# ---- La entrada: ventanas de 30 s, 22 canales, hasta 128 Hz, sin filtrar ----
CANALES = ['FP1-F7', 'F7-T7', 'T7-P7', 'P7-O1', 'FP1-F3', 'F3-C3', 'C3-P3', 'P3-O1', 'FP2-F4', 'F4-C4', 'C4-P4', 'P4-O2',
           'FP2-F8', 'F8-T8', 'T8-P8', 'P8-O2', 'FZ-CZ', 'CZ-PZ', 'P7-T7', 'T7-FT9', 'FT9-FT10', 'FT10-T8']
VENTANA_S = 30                 # como dice el artículo (su código usa 28 s) (*)
CLIP_S = 60                    # un clip del TFM = dos ventanas
TROZO_MUESTRAS = 256           # cada columna del dibujo es 1 s...
SALTO_MUESTRAS = 128           # ...y se avanza medio segundo
BINS_HZ = [(1, 57), (64, 117), (124, 129)]   # frecuencias que se quedan: sin 0 Hz ni la red eléctrica (57-63 y 117-123)
PASO_GUARDADO = 0.025          # el dibujo se guarda en enteros de 0 a 255 (log10 de 0 a 6,4) para que quepa en memoria (*)

# ---- La red y cómo aprende ----
LR = 5e-4
LOTE = 32
EPOCAS_MAX = 50
PACIENCIA = 10
PARTE_VALIDACION = 0.25        # el último 25 % del estudio de cada clase decide cuándo parar
SEMILLAS = (0, 1)              # como él: dos veces y la media
LOTE_PUNTUAR = 256

# ---- El estudio como el de Truong ----
SALTO_PREICTAL_S = 7.5         # ventanas ⏳ solapadas: una cada 7,5 s. Él usa un salto distinto en cada niño (1,2-8 s casi siempre) (*)
SEPARACION_MIN = 10            # calma de estudio a menos de esto de la del examen: fuera (*)

# ---- Los cuatro modelos: dos cerebros x dos formas de estudiar ----
MODELOS = {
    'A': 'A · XGBoost · nuestro estudio (el de hoy)',
    'B': 'B · XGBoost · estudio como Truong',
    'C': 'C · red de Truong · nuestro estudio',
    'D': 'D · red de Truong · estudio como Truong',
}
BASE = 'A'
REDES = ('C', 'D')

# ---- Las tres formas de medir ----
MEDIDAS = {
    'nuestra': '1 · la del TFM',
    'calma_lejana': '2 · la del TFM, solo con calma a ≥ 4 h',
    'truong': '3 · la de Truong (≥ 4 h y 8 de 10 ventanas)',
}
CALMA_LEJANA_H = 4
VENTANAS_ALARMA = 10           # se miran las 10 últimas ventanas de 30 s (5 min)...
POSITIVAS_ALARMA = 8           # ...y suena si 8 pasan de 0,5

# ---- ¿Se reproduce a Truong? Con sus niños y midiendo como él, el modelo D tiene que cumplir las dos ----
FA_CERCA = 0.24                # como mucho 1,5 veces sus 0,16 falsas alarmas por hora
CRISIS_CERCA = 0.71            # como mucho 10 puntos menos que su 81 % de crisis avisadas
