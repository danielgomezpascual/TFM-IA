"""Parámetros de las medidas de ritmo y evolución (F04.18.TUSZ). Fijados el 2026-12-17, ANTES de ejecutar.

Motivo para cambiar: que cambie qué se mide o cuándo se acepta. Es UNA sola prueba: si falla, no hay segunda variante.
"""

# 1) Cambio: frente a hace 12, 24 y 36 s. Al empezar el fichero, frente a lo primero que haya.
RETRASOS_S = (12, 24, 36)
# 2) Extensión: un canal "cambia" si su nivel sube o baja 0,3 en log10 (el doble o la mitad de amplitud).
CAMBIO_LOG = 0.3
# 3) Músculo: suben las bandas rápidas (beta y gamma) y las lentas (delta y theta) no llegan a 0,15.
CAMBIO_LENTO_LOG = 0.15
# 4-6) Ritmo, en ventanas de 4 s
VENTANA_S = 4
RITMO_MIN_HZ, RITMO_MAX_HZ = 1.5, 20.0      # dónde se busca el ritmo
PASO_ALTO_HZ, PASO_BAJO_HZ = 1.0, 25.0       # fuera la deriva lenta y lo más rápido (casi todo músculo)
REDUCIR = 2                                  # una muestra de cada 2 (128 Hz): sobra para 25 Hz y va más rápido
REGULAR = 0.5                                # a partir de aquí, la ventana tiene ritmo (1 = perfecto, 0 = ruido)
MISMA_FRECUENCIA = 0.15                      # dos canales llevan el mismo ritmo si difieren menos de un 15 %

# La calma de los pacientes sin crisis: la versión que se quedó en F04.17.TUSZ
CANDIDATO_CALMA = 'calma_25'

# Cuándo se queda (regla acordada en el debate). Se compara con las mismas falsas alarmas, sin marcas.
LIMITES = (8, 8.5, 9, 9.5, 10, 10.5, 11, 11.5, 12, 12.5, 13)   # límites al elegir; se usa el que iguala las falsas
MISMAS_FALSAS = 0.5                          # cuántas falsas más se admiten, como mucho, por 24 h
MEJORA_FOCAL = 0.02                          # a) episodios focales: al menos 2 puntos más
PERDIDA_REPASO = 0.01                        # f) con repaso, los focales no bajan más de 1 punto
