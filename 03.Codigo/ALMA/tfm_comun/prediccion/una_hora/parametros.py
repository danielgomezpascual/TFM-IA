"""
Parámetros de F03.21.CHB, fijados el 2026-12-22 antes de ejecutarlo.

Motivo para cambiar: que cambien las distancias, los modelos o cuándo una respuesta es "sí".

La sensibilidad a 1 h estaba prevista desde el 2026-11-22 (umbrales_chbmit.py: "2 h es el principal; 1 h y 4 h, sensibilidad"). El modelo es el
oficial, congelado: ni la red, ni las semillas, ni el listón se cambian aquí, salga lo que salga.
"""

from tfm_comun.adaptador.parametros import UMBRAL_PLANO_UV

CARPETA = '21_una_hora'
OFICIAL_H, NUEVA_H = 2, 1                          # la distancia mínima a cualquier crisis: la misma para la calma y para las crisis
MINUTO_S = 60

# ---- El modelo oficial y con quién se compara ----
MODELOS = {'G': 'G · GRU, el modelo oficial', 'X': 'X · XGBoost, la referencia'}
CONTROLES = {'momento': '🕒 solo el momento de la grabación', 'reloj': '⏰ solo la hora y la última crisis'}
LISTON = {'G': 0.8, 'X': 0.5, 'momento': 0.5, 'reloj': 0.5}
VARIANTE_GRU = {'G': (False, False)}               # la de F03.18.CHB, con sus diez semillas

# ---- Los exámenes ----
EXAMENES = {'dos_horas': 'a 2 h', 'una_hora': 'a 1 h', 'una_hora_pasado': 'a 1 h, solo con el pasado'}
PICO_PLANO_UV = UMBRAL_PLANO_UV                    # un minuto que no llega a esto está plano (electrodos sueltos): fuera, como en F02.05 y F02.06.CHB

# ---- Cuándo la respuesta es "sí" ----
ALFA = 0.05                                        # avisa más que el azar; y para comparar la AUC niño a niño
AZAR_AUC = 0.5                                     # la AUC se distingue del azar si su intervalo (95 %) queda entero por encima
