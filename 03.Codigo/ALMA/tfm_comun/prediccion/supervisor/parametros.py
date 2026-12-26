"""
Parámetros de F03.23.CHB, fijados el 2026-12-23 antes de ejecutarlo.

Motivo para cambiar: que cambie qué mira el supervisor, cómo aprende o cuándo se acepta.

La GRU oficial no se toca. El supervisor solo puede CALLAR un aviso: nunca añade uno.
"""

import numpy as np

CARPETA = '23_supervisor'
LISTON_GRU = 0.8                                   # el oficial (decisión del 2026-12-22)

# ---- Los modelos ----
MODELOS = {
    'S': 'S · supervisor (la nota y el EEG)',
    'N': 'N · supervisor que solo ve la nota',         # para saber si el EEG aporta algo. No es candidato
}
CANDIDATO = 'S'

# ---- La memoria del supervisor ----
# Cada ⏳ dura 30 min y empieza sin nada antes; la calma viene en tramos largos. "Hay minutos anteriores" delataría la calma.
# Por eso la calma se corta en bloques de 30 min y la memoria empieza de cero en cada uno, igual que en los ⏳.
BLOQUE_MIN = 30
MEMORIA_MIN = 5
SALTO_MAXIMO_S = 61                                # si entre dos minutos hay más, la memoria también empieza de cero

# ---- Lo que mira ----
DE_LA_NOTA = {
    'nota': 'la nota de la GRU',
    'nota_media': 'la nota media de los últimos 5 min',
    'nota_subida': 'cuánto sube frente a esa media',
    'altos': 'qué parte de los últimos 5 min llega al listón',
}
DEL_EEG = {                                        # todas frente a la calma de estudio del niño: 0 = lo normal en él
    'pico': 'lo más alto del minuto (µV): movimiento o golpes',
    'saltos': 'el segundo más fuerte frente al resto: un tirón',
    'canal_raro': 'un canal que no se parece a los demás: electrodo suelto',
    'musculo': 'fuerza de 25 a 40 Hz: músculo',
    'lentas': 'fuerza de 1 a 3 Hz: sueño, parpadeo',
    'theta': 'fuerza de 4 a 7 Hz: somnolencia',
    'alfa': 'fuerza de 8 a 12 Hz: ojos cerrados',
    'beta': 'fuerza de 13 a 24 Hz: alerta',
}
MEDIDAS = {'S': [*DE_LA_NOTA, *DEL_EEG], 'N': list(DE_LA_NOTA)}
BANDAS_HZ = {'lentas': (1, 3), 'theta': (4, 7), 'alfa': (8, 12), 'beta': (13, 24), 'musculo': (25, 40)}
TOPE_Z = 6                                         # un valor disparatado cuenta como 6 veces lo normal, no más

# ---- Cómo aprende ----
C = 1.0                                            # regresión logística; cada niño suma 1 en cada clase, haya tenido 1 aviso o 600
CERCA_H = 2                                        # la calma 1-2 h ANTES de una crisis no se estudia: podrían ser avisos tempranos (F03.21.CHB)
SEGUNDOS_MINIMOS = 60                              # solo se estudian minutos enteros

# ---- Las alarmas ----
MENOS_FA = 0.25                                    # el objetivo: un 25 % menos de falsas alarmas que la GRU oficial
LISTONES_GRU = tuple(np.round([*np.arange(0.80, 0.995, 0.01), 0.995], 3))
LISTONES_SUPERVISOR = tuple(np.round(np.arange(0, 1, 0.02), 2))    # 0 = no calla nada
OBJETIVOS_CURVA = (1.0, 0.9, 0.75, 0.6, 0.45, 0.3) # para la figura, en partes de las FA/h oficiales. No deciden nada

# ---- Cuándo se acepta ----
BAJADA_FA = 0.20                                   # tiene que quitar al menos esto (se busca el 25 %, pero el listón se elige con otros niños)
PERDIDA_CRISIS = 0.05                              # y perder como mucho 5 puntos de crisis avisadas
MARGEN_FA = 0.05                                   # frente a subir el listón: sus FA/h no pueden pasar de las de la GRU en más de esto
ALFA = 0.05                                        # avisar más que el azar, y ganar a subir el listón crisis a crisis (McNemar)
