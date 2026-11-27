"""
Canales del EEG comunes a los dos corpus: qué es cada electrodo del sistema 10-20.

Motivo para cambiar: que aparezcan canales nuevos o cambie cómo se clasifican.
Es el equivalente, para los canales, de lo que son las etiquetas de crisis:
aquí se decide el TIPO de cada canal y la REGIÓN y el LADO de cada electrodo; sus
iconos están en iconos.py y sus colores en colores.py.

Lo propio de cada corpus (montajes, referencias, cómo vienen escritos los nombres en el EDF)
está en su paquete: tfm_comun/dataset/tusz/canales.py (🏥 TUSZ), tfm_comun/dataset/chbmit/ (🧒 CHB-MIT).
Los nombres que se usan aquí ya están limpios: 'FP1', 'T3', 'EKG1'...

Imagen: tfm_comun/imagenes/canales_region_lado.png (región y lado de cada electrodo 10-20)
"""

# Electrodos del sistema 10-20 (los de TUSZ y CHB-MIT) y región de la cabeza de cada uno
REGION_ELECTRODO = {
    'FP1': 'frontopolar', 'FP2': 'frontopolar',
    'F7': 'frontal', 'F3': 'frontal', 'FZ': 'frontal', 'F4': 'frontal', 'F8': 'frontal',
    'C3': 'central', 'CZ': 'central', 'C4': 'central',
    'T1': 'temporal', 'T2': 'temporal', 'T3': 'temporal', 'T4': 'temporal',
    'T5': 'temporal', 'T6': 'temporal',
    'P3': 'parietal', 'PZ': 'parietal', 'P4': 'parietal',
    'O1': 'occipital', 'OZ': 'occipital', 'O2': 'occipital',
    'A1': 'auricular', 'A2': 'auricular',
}
ELECTRODOS_1020 = set(REGION_ELECTRODO)
REGIONES = ['frontopolar', 'frontal', 'central', 'temporal', 'parietal', 'occipital', 'auricular']

# Tipos de canal (los de MNE) y qué son
DESCRIPCION_TIPO = {
    'eeg': 'electrodo de cuero cabelludo del sistema 10-20',
    'ecg': 'electrocardiograma (actividad del corazón)',
    'eog': 'electrooculograma (movimientos de los ojos)',
    'emg': 'electromiograma (actividad muscular)',
    'stim': 'marcador de estímulo (fotoestimulación con luz)',
    'resp': 'respiración',
    'misc': 'otros: electrodos especiales, canales sin uso o calculados por el equipo',
}

# Canales 'misc' con nombre conocido
DESCRIPCION_MISC = {
    'PG1': 'electrodo nasofaríngeo', 'PG2': 'electrodo nasofaríngeo',
    'SP1': 'electrodo esfenoidal', 'SP2': 'electrodo esfenoidal',
    'C3P': 'electrodo extra (fuera del 10-20)', 'C4P': 'electrodo extra (fuera del 10-20)',
    'IBI': 'calculado por el equipo (intervalo entre ráfagas)',
    'BURSTS': 'calculado por el equipo (ráfagas)',
    'SUPPR': 'calculado por el equipo (supresión)',
}


def tipo_canal(nombre):
    """Tipo de canal de MNE ('eeg', 'ecg', 'eog', 'emg', 'stim', 'resp' o 'misc') a partir del nombre limpio.

    Es importante porque MNE solo trata como EEG los canales de tipo 'eeg': el resto (corazón,
    ojos, fotoestimulación...) no se mezcla con el EEG al filtrar, dibujar o calcular el montaje.
    Ejemplos: 'FP1' -> 'eeg' · 'EKG1' -> 'ecg' · 'LOC' -> 'eog' · 'PHOTIC' -> 'stim' · '26' -> 'misc'.
    Qué es cada tipo: DESCRIPCION_TIPO.
    """
    if nombre in ELECTRODOS_1020:
        return 'eeg'
    if nombre.startswith(('EKG', 'ECG')):
        return 'ecg'
    if nombre in ('LOC', 'ROC') or nombre.startswith('EOG'):
        return 'eog'
    if nombre.startswith('EMG'):
        return 'emg'
    if nombre.startswith('PHOTIC'):
        return 'stim'
    if nombre.startswith('RESP'):
        return 'resp'
    return 'misc'


def region_electrodo(nombre):
    """Región de la cabeza de un electrodo 10-20 (frontopolar, frontal, central, temporal, parietal,
    occipital o auricular); None si no es un electrodo 10-20.

    La letra del nombre indica la región: FP = frontopolar, F = frontal, C = central, T = temporal,
    P = parietal, O = occipital, A = auricular (orejas). Ejemplo: 'FP1' -> 'frontopolar'.

    Imagen: tfm_comun/imagenes/canales_region_lado.png
    """
    return REGION_ELECTRODO.get(nombre)


def descripcion_canal(nombre):
    """Texto corto que explica qué es un canal (para las tablas del inventario de canales).

    Primero mira su tipo (DESCRIPCION_TIPO); si es 'misc', busca su nombre en DESCRIPCION_MISC;
    si es un número ('26') es una entrada del amplificador sin electrodo; si empieza por DC, una
    entrada de corriente continua. Si no encaja en nada: 'desconocido'.
    Ejemplo: 'SP1' -> 'electrodo esfenoidal'.
    """
    tipo = tipo_canal(nombre)
    if tipo != 'misc':
        return DESCRIPCION_TIPO[tipo]
    if nombre in DESCRIPCION_MISC:
        return DESCRIPCION_MISC[nombre]
    if nombre.isdigit():
        return 'entrada del amplificador sin electrodo (sin uso)'
    if nombre.startswith('DC'):
        return 'entrada de corriente continua del equipo (sin uso)'
    return 'desconocido'


def lado_electrodo(nombre):
    """Lado de la cabeza de un electrodo 10-20, según la última cifra de su nombre.

    Convención del sistema 10-20: número impar -> 'izquierdo' (FP1, C3, A1), número par -> 'derecho'
    (FP2, C4, A2) y 'Z' (de zero) -> 'línea media' (FZ, CZ, PZ). Sirve para distinguir electrodos de la
    misma región en las figuras (FP1 frente a FP2) y para ver asimetrías de las crisis focales.

    Imagen: tfm_comun/imagenes/canales_region_lado.png
    """
    if nombre.endswith('Z'):
        return 'línea media'
    return 'izquierdo' if int(nombre[-1]) % 2 else 'derecho'


# Los 16 canales bipolares que tienen a la vez 🏥 TUSZ (montaje TCP) y 🧒 CHB-MIT (doble banana), con los nombres
# antiguos del 10-20 (los de TUSZ). Son la entrada común de los dos corpus a partir de la Fase 2:
# las cuatro cadenas temporales (izquierda y derecha) y las cuatro parasagitales.
# CHB-MIT los escribe con los nombres modernos de cuatro electrodos (T7 = T3, T8 = T4, P7 = T5, P8 = T6):
# ver tfm_comun/dataset/chbmit/canales.py.
CANALES_BIPOLARES_COMUNES = [
    'FP1-F7', 'F7-T3', 'T3-T5', 'T5-O1',      # temporal izquierda
    'FP2-F8', 'F8-T4', 'T4-T6', 'T6-O2',      # temporal derecha
    'FP1-F3', 'F3-C3', 'C3-P3', 'P3-O1',      # parasagital izquierda
    'FP2-F4', 'F4-C4', 'C4-P4', 'P4-O2',      # parasagital derecha
]
