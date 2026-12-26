"""
Parámetros de la detección general en 🏥 TUSZ (F03.02.TUSZ): todo se fija AQUÍ, antes de mirar 🟢 eval.

Motivo para cambiar: que cambie el umbral, la rejilla de ajustes o cómo se calcula el intervalo de confianza.

En sencillo: en 🏥 TUSZ hay tres particiones oficiales (con pacientes distintos):
    🔵 train -> para aprender.
    🟡 dev   -> para ELEGIR (qué ajustes de XGBoost, qué normalización). Se puede mirar todo lo que se quiera.
    🟢 eval  -> el examen final. Se mira UNA vez, con todo ya elegido. Si se eligiera mirando 🟢 eval, la nota
               saldría inflada (como repetir un examen hasta aprobarlo).
"""

# La nota del modelo va de 0 a 1. Se dice "crisis" desde 0,5: al entrenar, ⚡ y 💤 pesan lo mismo (F02.06.TUSZ),
# así que 0,5 es "igual de probable una cosa que la otra". No se ajusta mirando el examen.
UMBRAL_DETECCION = 0.5

# Rejilla PEQUEÑA de XGBoost, elegida con 🟡 dev (cada combinación = un modelo de 🔵 train puntuado en 🟡 dev).
#   max_depth: cuántas preguntas seguidas hace cada árbol (3 = prudente, 6 = más detalle).
#   n_estimators: cuántos árboles. learning_rate: cuánto corrige cada árbol a los anteriores.
# En 🏥 TUSZ hay ~17.000 clips para aprender (en 🧒 CHB-MIT, unos cientos por ronda): se pueden permitir árboles
# algo más grandes que en F03.02.CHB.
REJILLA_XGBOOST_TUSZ = [
    {'max_depth': 3, 'n_estimators': 200, 'learning_rate': 0.05},   # = el de 🧒 CHB-MIT (F03.02.CHB)
    {'max_depth': 4, 'n_estimators': 400, 'learning_rate': 0.05},
    {'max_depth': 6, 'n_estimators': 400, 'learning_rate': 0.05},
]

# Intervalo de confianza de la AUC: se repite el examen sorteando PACIENTES (no clips), porque los clips de un mismo
# paciente se parecen mucho entre sí. 95 % = el intervalo deja fuera el 2,5 % de cada lado.
VECES_INTERVALO = 500
NIVEL_INTERVALO = 0.95

# Duración de un clip de 🏥 TUSZ (F02.05) y de una hora, para pasar clips a horas
CLIP_S = 12
HORA_S = 3600

# Mínimo de crisis o de pacientes para dar una cifra por grupo (por tipo de crisis, por paciente) sin aviso
MINIMO_CRISIS_TIPO = 5
MINIMO_PACIENTES_TIPO = 3

SEMILLA_DETECCION = 42
