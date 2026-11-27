"""
Canales de 🧒 CHB-MIT: cómo vienen escritos en el EDF y qué es cada uno.

Motivo para cambiar: que aparezcan canales nuevos o cambie cómo se clasifican.
Lo común a los dos corpus (región y lado de cada electrodo 10-20) está en dataset/canales.py.

Cómo vienen:
    - Casi siempre en MONTAJE BIPOLAR ("doble banana"): cada canal es la resta de dos electrodos, 'FP1-F7'.
    - Algunos ficheros vienen en REFERENCIAL: cada electrodo contra una referencia ('FP1-CS2', 'FC1-Ref').
    - Canales vacíos: '-' o '.' (huecos que deja el equipo).
    - Otros: 'ECG', 'EKG1-EKG2' (corazón), 'LOC-ROC' (ojos), 'VNS' (estimulador del nervio vago).
    - MNE renombra los canales repetidos añadiendo '-0', '-1' ('T8-P8-0', 'T8-P8-1').

Nombres de los electrodos: CHB-MIT usa la nomenclatura moderna del 10-20 y TUSZ la antigua para cuatro
electrodos temporales (ver NOMBRE_ANTIGUO). Para comparar los dos corpus hay que traducirlos (Fase 2).

Canales comunes: los 16 bipolares que tienen los dos corpus (CANALES_BIPOLARES_COMUNES, en dataset/canales.py)
se escriben aquí con los nombres de CHB-MIT (CANALES_COMUNES_CHBMIT). Casi todos los ficheros los traen tal cual;
los referenciales los permiten calcular restando electrodos (reconstruible_desde_referencial).
"""

import re

from tfm_comun.dataset.canales import CANALES_BIPOLARES_COMUNES

# Nomenclatura moderna (CHB-MIT) -> antigua (TUSZ) de los electrodos temporales
NOMBRE_ANTIGUO = {'T7': 'T3', 'T8': 'T4', 'P7': 'T5', 'P8': 'T6'}

# Referencias de los montajes referenciales que aparecen en CHB-MIT
REFERENCIAS_CHBMIT = {'CS2': 'electrodo de referencia CS2', 'REF': 'referencia del equipo (Ref)'}

_ELECTRODO = r'[A-Z]{1,3}\d{0,2}Z?'
_BIPOLAR = re.compile(rf'^({_ELECTRODO})-({_ELECTRODO})$')


# Erratas en los nombres de canal del corpus: en chb12_28 y chb12_29 el electrodo O1 aparece como '01' (cero-uno)
ERRATAS_NOMBRE = {'01': 'O1'}


def limpiar_nombre_canal(nombre):
    """Nombre en mayúsculas, sin el '-0' / '-1' que añade MNE a los repetidos y con las erratas corregidas.

    Ejemplos: 'T8-P8-1' -> 'T8-P8' · 'fp1-f7' -> 'FP1-F7' · '01' -> 'O1' (errata de chb12).
    """
    limpio = re.sub(r'-\d$', '', nombre.strip()).upper()
    return ERRATAS_NOMBRE.get(limpio, limpio)


def tipo_canal(nombre):
    """Tipo de canal de MNE ('eeg', 'ecg', 'eog' o 'misc') a partir del nombre de CHB-MIT.

    Ejemplos: 'FP1-F7' -> 'eeg' · 'FP1-CS2' -> 'eeg' · 'ECG' -> 'ecg' · 'LOC-ROC' -> 'eog' · '-' -> 'misc'.
    """
    nombre = limpiar_nombre_canal(nombre)
    if nombre in ('-', '.', '') or nombre.isdigit():
        return 'misc'
    if nombre.startswith(('ECG', 'EKG')):
        return 'ecg'
    if nombre.startswith(('LOC', 'ROC')):
        return 'eog'
    if nombre in ('VNS', 'LUE-RAE'):
        return 'misc'
    return 'eeg' if _BIPOLAR.match(nombre) or re.fullmatch(_ELECTRODO, nombre) else 'misc'


def electrodos_canal(nombre):
    """Los dos electrodos de un canal bipolar: 'FP1-F7' -> ('FP1', 'F7'). None si no es de la forma A-B."""
    encontrado = _BIPOLAR.match(limpiar_nombre_canal(nombre))
    return encontrado.groups() if encontrado else None


def montaje_de(canales):
    """Montaje de un fichero a partir de sus canales: 'bipolar', 'referencial' o 'mixto'.

    Bipolar = los canales EEG son restas entre electrodos del cuero cabelludo ('FP1-F7').
    Referencial = cada electrodo contra una referencia ('FP1-CS2', 'FC1-Ref') o solo ('FP1').
    """
    eeg = [limpiar_nombre_canal(c) for c in canales if tipo_canal(c) == 'eeg']
    referencia = [c for c in eeg if c.endswith(('-CS2', '-REF')) or '-' not in c]
    if not referencia:
        return 'bipolar'
    return 'referencial' if len(referencia) == len(eeg) else 'mixto'


# Nomenclatura antigua (TUSZ) -> moderna (CHB-MIT)
NOMBRE_MODERNO = {antiguo: moderno for moderno, antiguo in NOMBRE_ANTIGUO.items()}

# Los 16 canales bipolares comunes con los dos corpus, escritos como en CHB-MIT ('F7-T7' en vez de 'F7-T3')
CANALES_COMUNES_CHBMIT = ['-'.join(NOMBRE_MODERNO.get(e, e) for e in c.split('-')) for c in CANALES_BIPOLARES_COMUNES]


def canales_comunes_presentes(canales):
    """Cuántos de los 16 canales bipolares comunes trae un fichero TAL CUAL (como canal bipolar)."""
    presentes = {limpiar_nombre_canal(c) for c in canales}
    return sum(c in presentes for c in CANALES_COMUNES_CHBMIT)


def reconstruible_desde_referencial(canales):
    """True si los 16 canales comunes se pueden calcular restando electrodos de un montaje referencial.

    En referencial cada canal es un electrodo contra la misma referencia ('FP1-CS2', 'F7-Ref' o solo 'FP1');
    la resta de dos de ellos da el canal bipolar: (FP1 - ref) - (F7 - ref) = FP1 - F7.
    """
    electrodos = set()
    for c in canales:
        nombre = limpiar_nombre_canal(c)
        if tipo_canal(nombre) != 'eeg':
            continue
        if nombre.endswith(('-CS2', '-REF')):
            electrodos.add(nombre.rsplit('-', 1)[0])
        elif '-' not in nombre:
            electrodos.add(nombre)
    necesarios = {e for c in CANALES_COMUNES_CHBMIT for e in c.split('-')}
    return necesarios <= electrodos
