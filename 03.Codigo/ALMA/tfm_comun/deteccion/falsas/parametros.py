"""Parámetros de F04.22.TUSZ. Fijados el 2026-12-18, ANTES de ejecutar y DESPUÉS de conocer F04.19.TUSZ.

Motivo para cambiar: que cambie qué se considera cada rasgo, quién es "apto" o cuándo vale la segunda opinión.
"""

SEMILLA = 42

# ---- 1) Contar mejor ----
PEORES = 10                     # cuántos pacientes son "los peores" (los que más falsas suman)
MINUTO_INICIAL_S = 70           # 10 s que se descartan + el primer minuto (como examen_turnos.examinar)
HORAS_MINIMAS = 1.0             # con menos EEG, una sola falsa ya da una cifra enorme por 24 h

# ---- 2) El apellido de cada falsa ----
CERCA_CRISIS_S = 60             # no toca la crisis, pero está a menos de 60 s (la misma fusión que la alarma)
PICO_ARTEFACTO_UV = 500         # el primer límite de artefactos de F04.08.TUSZ
SUBE_LOG = 0.3                  # una banda "sube" si dobla su amplitud de siempre en ese paciente (log10)
QUIETA_LOG = 0.15               # y está "quieta" si no llega a esto (los dos, como en F04.18.TUSZ)
CANALES_MINIMOS = 4             # en al menos 4 de los 16 canales
POR_MIRAR = 4                   # falsas de cada uno de los 10 peores que se apuntan para verlas en la señal (40)

# ---- 3) Apto / no apto ----
# Se observa el principio del EEG de cada paciente. Si suena N veces o más, "no apto". Se juzga SOLO con lo que viene
# después. Principal: 60 min y 2 avisos (48 cada 24 h, 4 veces el tope de 12). El resto se enseña, pero no decide.
OBSERVAR_MIN, MAX_AVISOS = 60, 2
OBSERVAR_PRUEBAS_MIN, MAX_AVISOS_PRUEBAS = (30, 60, 120), (1, 2, 3)
MINIMO_DESPUES_MIN = 30         # hace falta al menos media hora después para poder juzgar
BAJAN_FALSAS = 0.25             # a) los aptos tienen al menos un 25 % menos de falsas / 24 h que todos juntos
MAX_NO_APTOS = 0.15             # b) como mucho un 15 % de pacientes no aptos
MAX_EPISODIOS_FUERA = 0.10      # c) como mucho un 10 % de los episodios son de pacientes no aptos
# d) el intervalo del 95 % de la bajada queda entero por debajo de 0

# ---- 4) La segunda opinión (estilo ALARM-Net, medRxiv 2026.05.17.26353436) ----
UMBRAL_PROPUESTA = 0.97         # el detector propone con un listón más bajo: el 3 % más alto de las notas
FUSION_PROPUESTA_S = 10         # une un parpadeo corto; la fusión de 60 s se aplica después, a lo aceptado
REVISAR_S = (0, 10, 20, 30, 60, 120)   # cuándo se revisa cada aviso, contando desde que nace (solo con lo ya visto)
PREVIO_S = 60                   # lo de justo antes del aviso
AJUSTES = {'max_depth': 3, 'n_estimators': 200, 'learning_rate': 0.05}     # los de la línea base; no se buscan otros
LISTONES = (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.93,
            0.95, 0.97, 0.98, 0.99, 0.995)
VENTAJA_EEG = 0.01              # si valen las dos versiones, la del EEG solo gana si avisa 1 punto más de focales
# Vale con las condiciones a)-e) de F04.18.TUSZ y, además, sonando como mucho el 3 % del tiempo sin crisis
# (marcas_parametros.MAX_TIEMPO_SONANDO). Es UNA sola prueba con dos versiones: si fallan, no hay una tercera.
