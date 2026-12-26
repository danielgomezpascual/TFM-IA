"""
Parámetros del cierre de la predicción (F03.16.CHB), fijados el 2026-12-22 antes de ejecutarlo.

Motivo para cambiar: que cambien los modelos, qué es una crisis limpia o cuándo se da por buena una respuesta.

Ojo: las crisis limpias se eligieron DESPUÉS de ver F03.13-F03.15 (allí ya salía la AUC con y sin otra crisis cerca). El modelo
oficial no se elige aquí: es la versión A porque ninguna otra pasó el listón en F03.00 ni en F03.13-F03.15.
"""

CARPETA = '16_cierre'
OFICIAL, SECUNDARIO, TONTO = 'A', 'B', 'tonto'
MODELOS = {
    'A': 'A · XGBoost, el modelo oficial',
    'B': 'B · XGBoost con mucha más calma (secundario)',
    'tonto': '🃏 el modelo tonto (apenas mira el EEG)',
}

# ---- Una crisis limpia ----
LIMPIA_H = 2               # 2 h sin crisis antes de que empiece su ⏳: lo mismo que se le pide a la calma
MIN_LIMPIAS = 3            # crisis limpias que necesita un niño para estudiar solo con ellas (así aprende con 2 o más)

# ---- Las tres formas de estudiar ----
ESTUDIOS = {
    'todo': 'con todas las demás crisis (como siempre)',
    'limpio': 'solo con crisis limpias',
    'pasado': 'solo con el pasado (como en la vida real)',
}
SEPARACION_MIN = 10        # hueco mínimo entre la calma de estudio y el examen, como en F03.15.CHB

# ---- Las 2 horas después de una crisis ----
TRAS_H = 2                                         # hasta dónde se mira
TRAS_TROZOS_MIN = ((0, 30), (30, 60), (60, 120))   # por trozos, para ver si se pasa
CONTROL_POR_NINO = 15      # minutos del examen que se leen también del EDF, para comprobar que se miden igual
MISMO_LADO = 0.95          # y el 95 % tiene que quedar en el mismo lado de la alarma

# ---- Cuándo la respuesta es "sí" ----
ALFA = 0.05                # avisar más que el azar, y ganar al modelo tonto
MINUTOS_TRAS_VECES = 1.5   # tras una crisis, como mucho 1,5 veces los minutos por encima de 0,5 que hay en calma
#   (no se usan las alarmas por hora: tras cada alarma hay 30 min de silencio, así que nunca pasan de 2 y siempre parecería bien)
