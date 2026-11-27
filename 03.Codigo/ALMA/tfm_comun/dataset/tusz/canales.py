"""
Canales de 🏥 TUSZ: montajes, referencias y nombres tal como vienen en el EDF.

Motivo para cambiar: que cambie cómo nombra TUSZ sus canales o aparezca un montaje nuevo.
Lo común a los dos corpus (tipo, región y lado de cada electrodo 10-20) está en dataset/canales.py.

Nombres en el EDF: 'EEG FP1-LE', 'EEG T3-REF', 'PHOTIC PH', 'DC1-DC'...
    - prefijo 'EEG ': lo pone el equipo a casi todo, aunque no sea EEG (p. ej. 'EEG EKG-LE').
    - sufijo: la referencia con la que se midió (ver REFERENCIAS).
"""

import re

# Referencias: respecto a qué se mide cada electrodo (sufijo del nombre en el EDF)
REFERENCIAS = {
    'LE': 'orejas unidas (linked ears): media de A1 y A2',
    'REF': 'referencia promedio (AR, averaged reference): media de todos los electrodos',
}

# Montajes de TUSZ (nombre de la carpeta del EDF)
MONTAJES_TUSZ = {
    '01_tcp_ar': 'referencia promedio (sufijo -REF), TCP de 22 canales',
    '02_tcp_le': 'orejas unidas (sufijo -LE), TCP de 22 canales',
    '03_tcp_ar_a': 'referencia promedio sin A1/A2, TCP de 20 canales',
    '04_tcp_le_a': 'orejas unidas sin A1/A2 (documentado, no aparece en v2.0.6)',
}


def referencia_canal(nombre_original):
    """Referencia con la que se midió un canal, leída del final de su nombre original en el EDF.

    'LE' = orejas unidas (linked ears); 'REF' = referencia promedio. Ver REFERENCIAS.
    Ejemplos: 'EEG FP1-LE' -> 'LE' · 'EEG T3-REF' -> 'REF' · 'PHOTIC PH' -> None.
    """
    encontrado = re.search(r'-(LE|REF)$', nombre_original.strip())
    return encontrado.group(1) if encontrado else None


def limpiar_nombre_canal(nombre):
    """Nombre corto y limpio de un canal: quita el prefijo 'EEG ' y el sufijo de referencia, y pasa a mayúsculas.

    Así todos los ficheros usan los mismos nombres, sea cual sea su referencia, y se pueden buscar
    los electrodos por nombre ('FP1', 'A1'...). Lo usa leer_edf() (tusz/edf.py) para renombrar el Raw.
    Ejemplos: 'EEG FP1-LE' -> 'FP1' · 'EEG T3-REF' -> 'T3' · 'PHOTIC PH' -> 'PHOTIC' · 'DC1-DC' -> 'DC1'.
    """
    nombre = re.sub(r'^EEG\s+', '', nombre.strip())
    nombre = re.sub(r'(-LE|-REF|-DC|\s+PH)$', '', nombre)
    return nombre.upper()
