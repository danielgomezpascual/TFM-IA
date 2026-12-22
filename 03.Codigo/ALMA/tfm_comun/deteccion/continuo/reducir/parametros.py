"""
Parámetros de F04.08.TUSZ "Reducir las falsas alarmas": los cuatro cambios, sus opciones y cómo se decide.

Motivo para cambiar: que cambien los cambios que se prueban, sus opciones o la regla para quedarse con uno.

⚠️ AÑADIDO DESPUÉS DE MIRAR (2026-12-03): se decidió al ver en F04.07.TUSZ que 3 pacientes acumulaban la mitad de
las falsas alarmas. Por eso, además de la cifra de 🟡 dev (optimista: se elige y se cuenta con los mismos pacientes),
cada peldaño se juzga con la CIFRA POR PLIEGUES: la regla se elige con 4/5 de los pacientes y se cuenta en el 1/5
restante. Así, probar más opciones no sale gratis.

La escalera (un cambio por peldaño; cada uno se monta sobre lo que se quedó en el anterior):
    0. base           -> la nota y la regla de F04.07.TUSZ (mezcla DCRNN + XGBoost).
    1. suavizado      -> la nota de cada clip pasa a ser la media de ese clip y los anteriores (ventana).
    2. artefactos     -> los clips con un pico de amplitud enorme (o planos) no pueden dar alarma.
    3. umbral_sesion  -> al conectar el EEG, unos minutos de calibración; si ese paciente da notas altas sin motivo,
                         su umbral sube (sin usar ninguna etiqueta).
    4. retroalimentacion -> cada alarma falsa (marcada por el cuidador) sube un poco el umbral de ese paciente.
"""

# Las opciones de cada peldaño (se prueban todas, con toda la rejilla de reglas de F04.07.TUSZ).
VENTANAS_SUAVIZADO = (2, 3, 4)                 # clips (24, 36, 48 s): media del clip y los anteriores
PICOS_ARTEFACTO_UV = (500, 1000, 2000)         # µV: por encima, el clip se considera artefacto y no da alarma
PICO_PLANO_UV = 5                               # µV: por debajo, el clip es plano (electrodo suelto) y tampoco
MINUTOS_CALIBRACION = (5, 10, 20)              # minutos al principio de cada sesión para calibrar el umbral
CUANTIL_CALIBRACION = 0.90                     # "lo alto que es la nota normal" de ese paciente en la calibración
PASOS_RETROALIMENTACION = (0.01, 0.02, 0.05)   # cuánto sube el umbral del paciente con cada falsa alarma
TOPE_UMBRAL = 0.99                             # el umbral nunca sube de aquí

PELDANOS = ('base', 'suavizado', 'artefactos', 'umbral_sesion', 'retroalimentacion')

# Cómo se decide (con la cifra por pliegues, frente al último peldaño que se quedó). Un cambio se QUEDA si:
#   a) detecta al menos MEJORA_MINIMA crisis más (≈ 1 % de 492) sin subir las falsas alarmas más de SUBIDA_FALSAS_MAXIMA, o
#   b) detecta las mismas crisis o más, con al menos BAJADA_FALSAS_MINIMA menos falsas alarmas.
# Si no, se descarta y el siguiente peldaño se monta sobre lo anterior.
MEJORA_MINIMA = 5
SUBIDA_FALSAS_MAXIMA = 0.10      # +10 %
BAJADA_FALSAS_MINIMA = 0.20      # -20 %
PLIEGUES = 5
SEMILLA_PLIEGUES = 42

# Además del criterio (MAX_FALSAS_24H: 12 al día desde el 2026-12-03; antes 24), se enseña lo que se consigue con menos falsas alarmas: es donde los papers de TUSZ
# nos sacan ventaja (≈ 40 % de crisis con 5-6 falsas alarmas al día).
LIMITES_FALSAS_24H = (6, 12, 24)

# ---- Con el examen en continuo con salto (clips cada 2 s) y el umbral relativo (F04.08.TUSZ, desde el 2026-12-15) ----
# Mismos cuatro cambios, con las opciones en SEGUNDOS y en la escala relativa (rango de la nota, F04.07.TUSZ):
VENTANAS_SUAVIZADO_S = (4, 8, 12)              # media de la nota de los últimos 4, 8 o 12 s (3, 5 o 7 clips)
PASOS_RETRO_RELATIVO = (0.1, 0.2, 0.4, 0.6, 0.8)   # cada falsa alarma marcada estrecha la parte de arriba un 10 … 80 %
# Cambiado después de mirar (2026-12-15, 1.ª ejecución de F04.08.TUSZ): la retroalimentación eligió el paso más grande (40 %)
# y el umbral más bajo de la rejilla (0,90), en el borde. Se amplían solo para la retroalimentación (escenario con app,
# no toca el modelo principal): pasos del 60 y 80 % y umbrales relativos 0,80 y 0,85.
UMBRALES_EXTRA_RETRO = (0.80, 0.85)
TOPE_RELATIVO = 0.99999                        # el umbral relativo nunca sube de aquí (0,001 % más alto)
# Cada opción de un cambio se prueba en 🟡 dev y se queda la de mayor sensibilidad equilibrada con ≤ 12 falsas / 24 h
# (como la regla de F04.07.TUSZ). Después se DECIDE por pliegues, cada uno con su regla propia (≤ 12 falsas / 24 h),
# frente a lo que se quedó en el peldaño anterior. Un cambio se QUEDA (fijado antes de mirar, 2026-12-15) si:
#   a) cumple la regla de las ausencias (≥ 8 de 12 pacientes igual o mejor y más que mejoran que empeoran) y no
#      pierde más de 2 puntos en el total de crisis, o
#   b) al menos 8 de 12 pacientes con ausencias quedan igual o mejor y el total de crisis SUBE al menos 2 puntos
#      (un cambio que ayuda a las focales sin tocar las ausencias también vale).
MEJORA_TOTAL_MINIMA = 0.02
# La retroalimentación necesita que alguien marque las falsas alarmas (el cuidador en la app): es otro escenario.
# Se dan siempre las dos cifras, y la cadena que va a 🟢 eval como modelo principal es la SIN retroalimentación.
