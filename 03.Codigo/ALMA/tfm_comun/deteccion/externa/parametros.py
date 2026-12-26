"""Parámetros de SeizureTransformer (F04.20.TUSZ). Fijados el 2026-12-17, ANTES de ejecutar.

Motivo para cambiar: que cambie cómo se usa la red externa o cuándo se acepta. Es UNA sola prueba, sin entrenar nada.

Red: Wu, Zhao y Yener (2025), arXiv 2504.00336, licencia MIT. Aprendió con 🔵 train de TUSZ y con Siena, y sus autores la
ajustaron con 🟡 dev: en 🟡 dev sale algo favorecida. En los pliegues haría trampa (ya ha visto a esos pacientes).
"""

from tfm_comun.entorno.rutas import RUTA_ALMA

RUTA_PESOS = RUTA_ALMA / 'modelos_externos' / 'seizuretransformer' / 'model.pth'
HUELLA_PESOS = '79b14e4715fef055ba252ae3f7a072325907e3d5d11bf91a8070d4220995f65d'   # SHA-256 del fichero original

# ---- Lo que la red espera (no se puede cambiar: aprendió así) ----
ELECTRODOS = ('FP1', 'F3', 'C3', 'P3', 'O1', 'F7', 'T3', 'T5', 'FZ', 'CZ', 'PZ', 'FP2', 'F4', 'C4', 'P4', 'O2', 'F8', 'T4', 'T6')
VENTANA_S = 60
PASO_BANDA_HZ, ORDEN_PASO_BANDA = (0.5, 120), 3
MUESCAS_HZ, CALIDAD_MUESCA = (1, 60), 30

# ---- La regla de sus autores: de probabilidades a crisis ----
UMBRAL_AUTORES = 0.8
MUESTRAS_LIMPIEZA = 5                        # quita puntas sueltas y rellena huecos de menos de 5 muestras
MIN_CRISIS_S = 2

# ---- Cómo se convierte en la nota de un clip de 12 s (los de F04.06.TUSZ) ----
BLOQUE_S = 2                                 # la nota es el mejor trozo de 2 s del clip: lo mínimo que piden sus autores
PASO_ATRAS_S = 4                             # mirando hacia atrás: una ventana de 60 s cada 4 s
LOTE = 64                                    # ventanas a la vez en la GPU (si falta memoria, bajar a 32)

# ---- La prueba rápida ----
CRISIS_PRUEBA, MINIMO_PRUEBA = 6, 4          # en al menos 4 de 6 crisis la nota tiene que subir dentro
DIFERENCIA_FUTURO = 0.05                     # borrar el futuro no puede mover la nota más que esto

# ---- La mezcla: los tres modelos pesan lo mismo. Cuándo merece la pena seguir: las condiciones a)-e) de F04.18.TUSZ ----
PESOS_MEZCLA = (1 / 3, 1 / 3, 1 / 3)
