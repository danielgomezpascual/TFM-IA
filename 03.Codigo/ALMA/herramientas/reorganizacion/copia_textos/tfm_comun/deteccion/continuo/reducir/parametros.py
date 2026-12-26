"""
Parámetros de F03.08.TUSZ "Reducir las falsas alarmas": los cuatro cambios, sus opciones y cómo se decide.

Motivo para cambiar: que cambien los cambios que se prueban, sus opciones o la regla para quedarse con uno.

⚠️ AÑADIDO DESPUÉS DE MIRAR (2026-12-03): se decidió al ver en F03.07.TUSZ que 3 pacientes acumulaban la mitad de
las falsas alarmas. Por eso, además de la cifra de 🟡 dev (optimista: se elige y se cuenta con los mismos pacientes),
cada peldaño se juzga con la CIFRA POR PLIEGUES: la regla se elige con 4/5 de los pacientes y se cuenta en el 1/5
restante. Así, probar más opciones no sale gratis.

La escalera (un cambio por peldaño; cada uno se monta sobre lo que se quedó en el anterior):
    0. base           -> la nota y la regla de F03.07.TUSZ (mezcla DCRNN + XGBoost).
    1. suavizado      -> la nota de cada clip pasa a ser la media de ese clip y los anteriores (ventana).
    2. artefactos     -> los clips con un pico de amplitud enorme (o planos) no pueden dar alarma.
    3. umbral_sesion  -> al conectar el EEG, unos minutos de calibración; si ese paciente da notas altas sin motivo,
                         su umbral sube (sin usar ninguna etiqueta).
    4. retroalimentacion -> cada alarma falsa (marcada por el cuidador) sube un poco el umbral de ese paciente.
"""

# Las opciones de cada peldaño (se prueban todas, con toda la rejilla de reglas de F03.07.TUSZ).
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
