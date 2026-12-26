"""Parámetros de lo normal de cada paciente (F02.05.TUSZ) y de las copias debilitadas (F02.07).

Motivo para cambiar: que cambien los minutos hacia atrás, la resolución, la historia mínima o las copias debilitadas.

Fijados ANTES de ver resultados (plan "detectar crisis débiles y cortas", regla 6, 2026-12-11).
"""

CARPETA = '05_fondo_paciente'          # outputs/fase_02_preparacion/tusz/05_fondo_paciente/


# ---------------------------------------------------------------------------------------------------------------------
# Lo normal del paciente
# ---------------------------------------------------------------------------------------------------------------------
MINUTOS_FONDO = 10                    # mediana de los 10 min ANTERIORES (Dani, 2026-12-11): estable, aunque tarda más
                                      # en arrancar en ficheros cortos
PASO_FONDO_S = 10                     # se calcula cada 10 s: un clip usa el fondo calculado justo antes de empezar
SUBMUESTREO_S = 2                     # dentro de la ventana se mira 1 segundo de cada 2 (300 de 600): misma mediana,
                                      # la mitad de cuentas
MIN_HISTORIA_S = 60                   # con menos de 1 min de historia (arranque del fichero) se usa el fondo GLOBAL
DESCARTE_INICIO_S = 10                # los primeros 10 s del fichero no cuentan (arranque del filtro, como F02.05)
SPLIT_FONDO_GLOBAL = 'train'          # el fondo global sale solo de 🔵 train (sin mirar dev ni eval)


# ---------------------------------------------------------------------------------------------------------------------
# Copias debilitadas (solo al entrenar, F02.07)
# ---------------------------------------------------------------------------------------------------------------------
TIPOS_DEBILITAR = ('absz', 'fnsz', 'gnsz')     # nunca tcsz (una tónico-clónica floja no existe) ni lo muscular
FACTOR_DEBIL = (0.5, 0.7)                       # el cambio sobre el fondo se multiplica por un número de este rango
                                                # (0,5: una subida ×16 queda en ×4). Plan, regla 2: sin mirar aaaaafcf
