"""
Parámetros de F03.18.CHB, fijados el 2026-12-22 antes de ejecutarlo.

Motivo para cambiar: que cambien las variantes de la GRU, la alarma o cuándo se da por buena una respuesta.

Ojo: que la GRU avisaba de 29 de 32 crisis se vio en F03.17.CHB, con ESTAS MISMAS CRISIS. Aquí se repite con semillas nuevas: eso dice si
dependía de la suerte al empezar a entrenar, no si funcionará con otros pacientes.
"""

CARPETA = '18_gru_mejor'

# ---- Las variantes ----
VARIANTES = {                                      # (¿⏳ solapados?, ¿más peso a lo cercano?)
    'G': (False, False),
    'GS': (True, False),
    'GP': (False, True),
    'GSP': (True, True),
}
MODELOS = {
    'X': 'X · XGBoost (la referencia)',
    'G': 'G · GRU, como en F03.17',
    'GS': 'GS · GRU + minutos solapados',
    'GP': 'GP · GRU + más peso a lo cercano',
    'GSP': 'GSP · GRU + las dos cosas',
}
BASE = 'G'
CONTROLES = {'momento': '🕒 solo el momento de la grabación', 'reloj': '⏰ solo la hora y la última crisis'}

SEMILLAS = tuple(range(100, 110))                  # diez, ninguna usada antes (F03.17.CHB: 0, 1 y 2)
SALTO_S = 15                                       # un minuto ⏳ cada 15 s: cuatro veces más ejemplos
PESO_LEJOS, PESO_CERCA = 0.5, 1.5                  # de 35 a 5 min antes de la crisis, en línea recta (media 1)

# ---- La alarma que insiste: la de Truong 2018 (8 de 10 medios minutos) con minutos enteros. No se ha elegido con datos nuestros ----
INSISTE_MINUTOS, INSISTE_POSITIVOS = 5, 4
REGLAS = {'hoy': 'la alarma de hoy (basta un minuto)', 'insiste': f'la alarma que insiste ({INSISTE_POSITIVOS} de los últimos {INSISTE_MINUTOS} minutos)'}

# ---- Cuándo la respuesta es "sí" ----
ALFA = 0.05
SUBIDA_AUC = 0.03                                  # una variante mejora a G si sube esto, con p corregida (× 3) < ALFA
BAJADA_FA, PERDIDA_CRISIS = 0.25, 0.05             # la alarma que insiste vale si quita un 25 % de FA/h y pierde 5 puntos o menos
# ---- El veredicto final ----
# ✅ candidata: con su alarma avisa más que el azar (p < ALFA) y su AUC supera, niño a niño, a X y a los dos controles (p < ALFA)
# 🟡 promete: solo lo primero.  ❌ no: ni eso
