"""
Parámetros de F03.25.CHB, fijados el 2026-12-24 antes de ejecutarlo.

Motivo para cambiar: que cambien las parejas de canales, las medidas o cuándo una respuesta es "sí".

Es la SEGUNDA y última candidata de esta ronda (la primera, la vigilia, no pasó en F03.24.CHB). Un solo juego de medidas, sin buscar el mejor.

Dos cambios tras leer cómo lo hacen otros autores, también antes de ejecutar: los ritmos lentos se miden en trozos de 4 s, y la sincronía tiene que
mejorar a "ritmos + vigilia", no solo a los ritmos.
"""

CARPETA = '25_sincronia'

# ---- La onda: la que guardó F03.22.CHB ----
FS_HZ = 200
MIN_SEGUNDOS = 20                                  # con menos señal no se mide: queda vacío y se rellena con lo típico del estudio

# ---- Qué se mide ----
BANDAS_HZ = {'delta': (1, 4), 'theta': (4, 8), 'alfa': (8, 13), 'beta': (13, 30), 'gamma': (30, 40.5)}      # [desde, hasta)
TROZO_S = {'delta': 4, 'theta': 4, 'alfa': 2, 'beta': 2, 'gamma': 2}      # las ondas lentas necesitan trozos más largos: en 2 s caben muy pocas
TIPOS = {
    'coherencia': 'si los dos canales suben y bajan juntos, con el mismo ritmo',
    'desfase': 'si uno va siempre un poco por delante del otro (no se deja engañar por una misma fuente vista desde dos sitios)',
}
GRUPOS = {
    'izquierdo': 'parejas dentro del lado izquierdo',
    'derecho': 'parejas dentro del lado derecho',
    'espejo': 'cada canal con su espejo del otro lado',
    'cruzadas': 'un canal de cada lado, en sitios distintos',
}
# Los canales van de 4 en 4: temporal izquierda, temporal derecha, parasagital izquierda y parasagital derecha (dataset/canales.py)
IZQUIERDA = (0, 1, 2, 3, 8, 9, 10, 11)
ESPEJO = {0: 4, 1: 5, 2: 6, 3: 7, 8: 12, 9: 13, 10: 14, 11: 15}

# ---- El filtro: una regresión logística, igual para todas las entradas ----
C = 0.01                                           # freno fuerte: hay pocas crisis para estudiar
MODELOS = {
    'R': 'R · logística, ritmos (160 medidas) + vigilia',
    'S': 'S · logística, solo sincronía (40 medidas)',
    'RS': 'RS · logística, ritmos + vigilia + sincronía',
    'G': 'G · la GRU (F03.24.CHB, sin la pista)',
    'GS': 'GS · la GRU + sincronía (media de G y S)',
}
APRENDEN = ('R', 'S', 'RS')
CONTROLES = {'V': 'V · solo vigilia', 'momento': '🕒 solo el momento de la grabación', 'reloj': '⏰ solo la hora y la última crisis'}

# ---- Cuándo la respuesta es "sí" ----
SUBIDA_AUC = 0.03                                  # RS frente a R, y GS frente a G
ALFA = 0.05                                        # Wilcoxon, persona a persona
COMPARACIONES = 2                                  # dos oportunidades de acertar (RS y GS): la p se multiplica por 2

# ---- Las alarmas ----
LISTON_GRU = 0.8                                   # el oficial
