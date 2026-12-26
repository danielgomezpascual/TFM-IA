"""
Parámetros de F03.26.CHB, fijados el 2026-12-24 antes de ejecutarlo.

Motivo para cambiar: que cambie la receta de una idea o cuándo una respuesta es "sí".

Ojo: la búsqueda se había CERRADO en F03.25.CHB, por una regla escrita antes. Dani la reabre para estas cuatro ideas. Hay que contarlo en la memoria.
Una sola receta por idea: si no sale, no se prueba otra versión.
"""

CARPETA = '26_cuatro_ideas'

# ---- Idea 1: el EEG perezoso ----
PENDIENTE_HZ, SIN_HZ = (2, 40), (7, 14)            # la cuesta del espectro, sin la zona donde suele haber un pico (alfa y husos del sueño)
MIN_SEGUNDOS = 20                                  # con menos señal no se mide

# ---- Idea 2: lo raro que es el minuto ----
COMPONENTES = 10                                   # con cuántos patrones se resume la calma del niño
ENCOGER = 0.1                                      # se mezcla cada tabla de parecidos con un 10 % de "todos los canales iguales e independientes"
BLOQUES = 5                                        # la calma de estudio se puntúa por turnos, para no compararla consigo misma

# ---- Idea 3: etiquetas dudosas ----
CREIBLES = 0.5                                     # de cada crisis, la GRU aprende con la mitad de los minutos ⏳ que mejor nota tienen
EPOCAS_CON_TODO = 3                                # las primeras épocas usa todos: al empezar aún no sabe cuáles son creíbles
MODELO_DUDOSAS = 'M'

# ---- Idea 4: el detector de la Fase 4 ----
CLIPS_S = (36, 40, 44, 48)                         # dónde empiezan los clips de 12 s: desde el 36 ya hay 36 s de historia dentro del minuto
FS_DETECTOR = 256

# ---- Los modelos ----
IDEAS = {
    '1 · EEG perezoso': 'GP',
    '2 · Rareza': 'GR',
    '3 · Etiquetas dudosas': 'M',
    '4 · Detector de la Fase 4': 'GD',
}
MODELOS = {
    'G': 'G · la GRU (F03.24.CHB, sin la pista)',
    'GP': 'GP · la GRU + EEG perezoso',
    'GR': 'GR · la GRU + rareza',
    'M': 'M · la GRU con etiquetas dudosas',
    'GD': 'GD · la GRU + detector',
}
SOLAS = {
    'P': 'P · solo EEG perezoso',
    'R': 'R · solo rareza (no aprende de las crisis)',
    'D': 'D · solo la nota del detector',
}
CONTROLES = {'V': 'V · solo vigilia', 'momento': '🕒 solo el momento de la grabación', 'reloj': '⏰ solo la hora y la última crisis'}

# ---- Cuándo la respuesta es "sí" ----
SUBIDA_AUC = 0.03
ALFA = 0.05                                        # Wilcoxon, persona a persona
COMPARACIONES = len(IDEAS)                         # cuatro oportunidades de acertar: la p se multiplica por 4
LISTON_GRU = 0.8
