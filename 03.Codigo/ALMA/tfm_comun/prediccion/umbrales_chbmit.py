"""
Umbrales de la predicción con preictal LARGO en 🧒 CHB-MIT (predicción por paciente).

Motivo para cambiar: que cambie algún umbral de CHB-MIT. Si se cambia un umbral, se cambia solo aquí.
Los de 🏥 TUSZ (preictal corto, por tipo de crisis) están en umbrales.py.

Todo en SEGUNDOS, salvo la lista de umbrales que se comparan, que va en minutos.

Los periodos alrededor de una crisis, en el tiempo del paciente (no dentro de un fichero):

    ... 💤 interictal ...  |  ⏳ preictal (SOP)  |  SPH  |  ⚡ crisis
                              30 min                5 min

- SOP (seizure occurrence period): el ⏳ preictal, el trozo antes de la crisis que el modelo aprende como
  "se acerca una crisis". Si el modelo avisa, la crisis debería llegar dentro de ese periodo.
- SPH (seizure prediction horizon): los minutos justo antes de la crisis que no se usan. Es la antelación
  mínima del aviso (tiempo para ponerse a salvo o tomar la medicación de rescate).
- Crisis líder: crisis sin otra crisis en el tiempo que necesita su preictal (SOP + SPH). Las crisis que
  llegan en racimo (poco después de otra) no tienen un preictal "limpio": su antes es el después de otra.
- Margen interictal: el 💤 interictal se toma lejos de cualquier crisis (antes y después), para que no sea
  ni preictal ni postictal.

Valores por defecto, como en el trabajo de referencia con CHB-MIT (Truong et al., 2018): SOP 30 min,
SPH 5 min, crisis a menos de 30 min de la anterior se tratan como una sola, pacientes con al menos 3 crisis
líderes y 3 h de interictal (lo mismo pide Gao et al., 2022). El interictal a más de 4 h es el de Truong et al.;
el protocolo de este TFM usa 2 h (ver MARGEN_INTERICTAL_S, decidido el 2026-11-22), con 4 h como sensibilidad.
Resumen de la literatura y por qué de cada valor: claude/papers_chbmit_prediccion.md (proyecto TFMM).
"""

SOP_S = 30 * 60                     # ⏳ preictal: 30 min
SPH_S = 5 * 60                      # antelación mínima del aviso: 5 min

# Crisis líder: tiempo mínimo sin crisis antes (desde el FINAL de la anterior). Por defecto, lo que ocupan
# el preictal y el SPH: así ninguna otra crisis cae dentro del preictal de una crisis líder.
UMBRAL_LIDER_S = SOP_S + SPH_S      # 35 min

# Umbrales de crisis líder que se comparan en F01.02.CHB (minutos)
UMBRALES_LIDER_COMPARACION_MIN = [35, 60, 120, 240]

# El preictal tiene que estar grabado: proporción mínima del SOP que tiene que haber señal (no hueco)
COBERTURA_PREICTAL_MINIMA = 0.5

# 💤 interictal: a más de este tiempo de cualquier crisis (antes y después). Protocolo principal, fijado el 2026-11-22.
MARGEN_INTERICTAL_S = 2 * 3600      # 2 h

# Márgenes interictales que se comparan en F01.02.CHB (horas). 2 h es el principal; 1 h y 4 h, sensibilidad.
MARGENES_INTERICTAL_COMPARACION_H = [1, 2, 4]

# Horas interictales mínimas para que un paciente entre en la predicción (sin 💤 no hay con qué comparar).
# 3 h como Truong 2018 y Gao 2022: con menos, la tasa de falsas alarmas por hora no se puede estimar bien
MIN_HORAS_INTERICTALES = 3

# Crisis líderes mínimas para que un paciente entre en la predicción: se valida dejando fuera una crisis
# cada vez, así que con 3 se entrena siempre con al menos 2
MIN_CRISIS_LIDERES = 3

# ---- Protocolo de alarma (Fase 3), fijado ANTES de ver resultados ----
# Se fija aquí para no elegirlo después mirando el examen (Desta 2026: protocolo principal prefijado y
# cualquier otro umbral solo como análisis exploratorio). Valores de Gao 2022 y Desta 2026.
SUAVIZADO_CAUSAL_S = 60             # media móvil CAUSAL (solo pasado) de la salida del modelo
UMBRAL_ALARMA = 0.5                 # con entrenamiento equilibrado 1:1
REFRACTARIO_S = SOP_S               # tras una alarma no se da otra durante el SOP (la alarma "dura" el SOP)
