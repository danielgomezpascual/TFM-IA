"""
Parámetros de la red de la rama de las ausencias (F03.17.TUSZ): todo se fija AQUÍ, antes de entrenar.

Motivo para cambiar: que cambie la red, su entrenamiento, la muestra de negativos o cómo se elige el detector.

En sencillo:
    - La red es la DCRNN que ganó en el detector general (F03.05.TUSZ, peldaño d0: desde cero y normalización global),
      sin tocar nada. Solo cambia lo que lee: clips de 4 s (4 pasos de 1 s) en vez de 12.
    - Se examina igual que el XGBoost de F03.15.TUSZ: 12 pliegues (uno por paciente con ausencias), los mismos pesos
      por grupos y las mismas cifras. Y en continuo, igual que en F03.16.TUSZ.
    - Para no tardar horas, los negativos se SUBMUESTREAN: todas las ausencias y, de cada paciente, como mucho
      MAX_CLIPS_PACIENTE_GRUPO clips de cada grupo. Los pesos por grupos (F03.15.TUSZ) siguen repartiendo el
      aprendizaje igual: lo que cambia es cuántos ejemplos de cada paciente ve la red, no cuánto pesa cada grupo.
"""

from tfm_comun.red.general.parametros import ARQUITECTURA_DCRNN, ENTRENO, PELDANOS_DCRNN, SEMILLAS as _SEMILLAS

CARPETA = '17_ausencias_red'

# ---- La red (la de F03.05.TUSZ, peldaño d0) ----
PELDANO_GENERAL = 'd0_cero_global'
ARQUITECTURA = dict(ARQUITECTURA_DCRNN)
NORMALIZACION = PELDANOS_DCRNN[PELDANO_GENERAL]['normalizacion']     # 'global'
AJUSTES = dict(ENTRENO)                                              # 30 épocas, paciencia 5, lote 256, lr 1e-3...
SEMILLAS = tuple(_SEMILLAS)                                          # (0, 1, 2): la nota es la media

# ---- Qué clips aprenden ----
MAX_CLIPS_PACIENTE_GRUPO = 300          # de cada paciente y grupo (💤 propio, ⚡ otras crisis, 💤 de los demás)
SEMILLA_MUESTRA = 42

# ---- Validación (para saber cuándo parar) ----
# Dentro de cada pliegue se apartan pacientes enteros: 2 de los 11 con ausencias (si no, no se puede medir la AUC de
# la ausencia) y un 10 % de los demás. No aprenden: solo dicen cuándo la red deja de mejorar.
VALIDA_CON_AUSENCIAS = 2
FRACCION_VALIDA_OTROS = 0.10

# ---- Con qué detector se queda la rama (fijado antes de mirar) ----
# Candidatos, de más sencillo a más complejo. El detector de ausencias va a ir AL LADO del general, así que se elige
# el que más ausencias añade a la UNIÓN con ≤ 12 falsas alarmas al día (cifra por pliegues de F03.16.TUSZ). Empate ->
# menos falsas alarmas -> el más sencillo. Siempre se enseñan también las cifras de cada uno solo.
CANDIDATOS = ('XGBoost', 'red', 'mezcla red + XGBoost')
