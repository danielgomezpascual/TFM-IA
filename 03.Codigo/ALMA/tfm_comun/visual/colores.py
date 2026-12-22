"""
Colores de las figuras.

Motivo para cambiar: que cambien los colores de las figuras.
matplotlib no dibuja bien los emojis, así que en las figuras se usan colores
a juego con los iconos de iconos.py.
No tiene funciones: solo diccionarios de colores. Se ven usados en casi todas las imágenes de
tfm_comun/imagenes/ (p. ej. COLORES_REGION en cabeza_capas.png y COLORES_BANDA en bandas_eeg.png).
"""

# Corpus (figuras de la comparativa COMP.01): 🏥 TUSZ en rojo oscuro y 🧒 CHB-MIT en negro, como los esquemas
COLORES_CORPUS = {'tusz': '#9b1b1e', 'chbmit': '#141414'}

# Particiones: azul 🔵, amarillo 🟡 y verde 🟢
COLORES_SPLIT = {'train': 'tab:blue', 'dev': 'goldenrod', 'eval': 'tab:green'}

# Etiquetas, a juego con sus iconos (🟥 fnsz rojo, 🟩 absz verde...)
COLORES_ETIQUETA = {
    'bckg': 'lightgray', 'seiz': 'black', 'sin_tipo': 'black',
    'fnsz': 'tab:red', 'gnsz': 'tab:blue', 'cpsz': 'tab:orange', 'absz': 'tab:green',
    'tcsz': 'tab:purple', 'tnsz': 'gold', 'spsz': 'tab:brown', 'mysz': 'dimgray',
}

# Periodos alrededor de una crisis (para predicción). 'margen' = SPH; 'ictal' = la crisis (negro, como ⬛ seiz)
COLORES_PERIODO = {'interictal': 'tab:gray', 'preictal': 'tab:cyan', 'margen': 'lightgray',
                   'postictal': 'thistle', 'ictal': 'black'}

# Clases de tramo, paleta pastel "Mar y fuego" (EN PRUEBA en F02.04.CHB; cuando se dé por buena sustituirá a
# COLORES_PERIODO en todo el TFM). Distintos de los colores de los esquemas (rojo/negro/gris) y del semáforo
# (verde/amarillo/rojo pastel), para que las clases destaquen. Cada clase tiene relleno pastel y borde oscuro
# del mismo tono: el borde es lo que separa las clases cuando las formas se solapan.
COLORES_CLASE = {'interictal': '#8FD3C8', 'preictal': '#FFB570', 'ictal': '#F29AC9'}    # relleno: 💤 aguamarina, ⏳ mandarina, ⚡ fucsia
BORDES_CLASE = {'interictal': '#2E8B7E', 'preictal': '#D9731A', 'ictal': '#B8327F'}     # borde, mismo tono más oscuro

# Papel de un trozo en una ronda: la CLASE manda el color; el papel solo cambia el relleno.
# Estudio = relleno lleno; examen = mismo color, más claro y rayado.
ESTILO_PAPEL = {'estudio': {'alpha': 1.0, 'hatch': None}, 'examen': {'alpha': 0.35, 'hatch': '///'}}

# Destacado: lo que se selecciona en un esquema o el resultado más importante de un notebook (dorado)
COLOR_DESTACADO = '#d4a017'
FONDO_DESTACADO = '#fff6d8'

# Esquemas descriptivos (diagramas, no datos): rojo y negro, como fase_02_preparacion/img/flujo_notebooks.png.
# Cabeceras negras con línea roja debajo, rojo oscuro de acento y fondo rosado para lo importante.
COLORES_ESQUEMA = {'negro': '#141414', 'rojo': '#9b1b1e', 'fondo_rojo': '#f7e8e8', 'gris': '#8a8a8a',
                   'fondo_gris': '#f2f2f2'}

# Tipos de canal, a juego con sus iconos (🧠 eeg, 🫀 ecg...)
COLORES_TIPO_CANAL = {'eeg': 'tab:pink', 'ecg': 'tab:red', 'eog': 'tab:cyan', 'emg': 'tab:orange',
                      'stim': 'gold', 'resp': 'tab:blue', 'misc': 'tab:gray'}

# Regiones de la cabeza, a juego con sus cuadrados (🟪 frontopolar, 🟦 frontal...)
COLORES_REGION = {
    'frontopolar': 'tab:purple', 'frontal': 'tab:blue', 'central': 'tab:green',
    'temporal': 'tab:orange', 'parietal': 'gold', 'occipital': 'tab:red', 'auricular': 'tab:brown',
}

# Lado de la cabeza (tipo de línea): distingue electrodos de la misma región (FP1 frente a FP2)
ESTILOS_LADO = {'izquierdo': '-', 'derecho': '--', 'línea media': ':'}

# Bandas de frecuencia: de la más lenta (morado oscuro) a la más rápida (amarillo)
COLORES_BANDA = {'delta': '#2a0593', 'theta': '#8f0da4', 'alfa': '#d04d73',
                 'beta': '#f58b47', 'gamma': '#e3b505'}
