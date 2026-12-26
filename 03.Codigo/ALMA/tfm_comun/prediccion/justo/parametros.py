"""
Parámetros de F03.17.CHB, fijados el 2026-12-22 antes de ejecutarlo.

Motivo para cambiar: que cambie el examen, qué es lo normal, los modelos o el listón.

Ojo: la idea de restar lo normal salió de una exploración de Claude CON ESTAS MISMAS CRISIS (unas 40 variantes). Que aquí salga bien
no es una prueba nueva para XGBoost. Lo que no se había mirado nunca es la GRU con esta entrada y este examen.
"""

CARPETA = '17_examen_justo'
ESQUEMA = 'vecino'

# ---- El examen justo ----
VECINDAD_H = 8             # la calma del examen: hasta 8 h antes o después del ⏳
SEPARACION_H = 1           # la calma de estudio, a 1 h o más de la del examen
MIN_CALMA = 30             # minutos de calma que hacen falta en el examen, y también en el estudio
MIN_LADO = 15              # "calma a los dos lados": 15 min o más antes y otros tantos después

# ---- Lo normal de las últimas horas ----
NORMAL_H = 12              # la media de las 12 h anteriores...
RECIENTE_MIN = 150         # ...sin las últimas 2 h y media, para que el ⏳ no se compare consigo mismo
MIN_HISTORIA = 15          # con menos minutos, se usa todo lo grabado antes del clip; si tampoco llega, no se resta nada

# ---- Los modelos ----
MODELOS = {
    'X': 'X · XGBoost, la entrada de hoy',
    'XN': 'XN · XGBoost, restando lo normal',
    'G': 'G · GRU, la entrada de hoy',
    'GN': 'GN · GRU, restando lo normal',
    'M': 'M · mezcla de XN y GN',
}
BASE = 'X'
MEZCLA = ('XN', 'GN')
CONTROLES = {'momento': '🕒 solo el momento de la grabación', 'historia': '📼 solo cuánta historia hay'}

# ---- La GRU: la de F03.05.CHB desde cero; lo único nuevo es que en cada época ve calma distinta ----
SEMILLAS = (0, 1, 2)

# ---- El listón ----
SUBIDA_AUC = 0.03          # de media por niño frente a X
ALFA = 0.05                # Wilcoxon niño a niño, con Bonferroni (× 4 modelos)
VECES_REMUESTREO = 10000   # para los intervalos (remuestreando niños)
