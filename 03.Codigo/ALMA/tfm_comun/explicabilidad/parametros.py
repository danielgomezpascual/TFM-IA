"""Parámetros de la explicabilidad de la detección (F06.01.TUSZ). Fijados el 2026-12-26, ANTES de ejecutar el notebook.

Declarado: al preparar el código se probaron 5 formas de hacer el mapa en 3 momentos de 🟢 eval (aaaaaarq_s014_t009 y
aaaaafcf_s009_t009). Se eligió la de los sorteos porque su mapa era el más fiable en los tres. No se miró si acertaba los canales.

Motivo para cambiar: que cambie qué se tapa, con qué, o cómo se lee el resultado.
"""

# Qué se tapa
# Una casilla = 1 segundo de 1 canal, como Tang 2022. Hay 16 x 12 = 192.
N_SORTEOS = 900                      # cuántas veces se tapa la mitad de las casillas al azar para hacer el mapa
FRENO = 20.0                         # al repartir la nota entre las casillas, evita dar mucho peso a una por casualidad
MIN_BAJADA_TODO = 1.0                # si al taparlo TODO la nota no baja ni 1 punto, el momento no se puede explicar así
N_RELLENOS = 3                       # se tapa con 3 calmas distintas y se hace la media: así no depende de una
MARGENES_CALMA_S = (60, 20, 5, 0)    # la calma, lejos de crisis y alarmas; si no hay bastante, se acepta más cerca

# Las 4 zonas: qué canales de los 16 comunes tiene cada una
ZONAS = {'temporal izquierda': (0, 1, 2, 3), 'temporal derecha': (4, 5, 6, 7),
         'centro izquierda': (8, 9, 10, 11), 'centro derecha': (12, 13, 14, 15)}

# Qué momentos se explican
MIN_CRISIS_EN_CLIP_S = 6             # el clip tiene que tener al menos la mitad dentro de la crisis (o casi toda, si es corta)
MAX_ACIERTOS_PACIENTE = 2            # para que un paciente con muchas crisis no mande
MAX_PERDIDAS_PACIENTE = 1
MAX_FALSAS_PACIENTE = 2

# ¿El mapa es de fiar? Se tapa de golpe lo más importante y se compara con tapar lo mismo al azar
PARTE_TAPADA = 0.20                  # el 20 % de las 192 casillas
SORTEOS_AZAR = 10
UMBRAL_TANG = 0.5                    # Tang: una casilla cuenta si llega a la mitad de la más importante

MIN_PACIENTES = 5                    # con menos pacientes no se da intervalo ni se concluye nada
VECES_INTERVALO = 2000               # sorteos de pacientes para los intervalos
SEMILLA = 42
