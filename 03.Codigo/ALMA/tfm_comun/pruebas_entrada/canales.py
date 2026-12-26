"""
Qué canales ve cada receta y cómo se sacan del EDF de 🧒 CHB-MIT cuando se piden más de los 16 comunes.

Motivo para cambiar: que cambien los canales de 'todos' o cómo se forman en CHB-MIT.

En sencillo: se lee SIEMPRE con todos los canales ('todos') y cada receta se queda con los suyos:
    'comunes' -> los 16 bipolares comunes de los dos corpus (los de hoy), en el orden de CANALES_BIPOLARES_COMUNES.
    'todos'   -> 🏥 TUSZ: los 22 del montaje TCP · 🧒 CHB-MIT: los 16 + FZ-CZ y CZ-PZ (18).
Así el EDF se lee una sola vez para las cuatro recetas.
"""

import numpy as np

from tfm_comun.adaptador.canales import indices_canales
from tfm_comun.pruebas_entrada.parametros import CANALES_EXTRA_CHBMIT
from tfm_comun.dataset.canales import CANALES_BIPOLARES_COMUNES
from tfm_comun.dataset.chbmit.canales import CANALES_COMUNES_CHBMIT, ERRATAS_NOMBRE, limpiar_nombre_canal, tipo_canal
from tfm_comun.senal.montaje import CANALES_TCP


def canales_todos(corpus):
    """Los canales que se leen del EDF: 22 (TCP) en 🏥 TUSZ y 18 en 🧒 CHB-MIT (los 16 comunes primero)."""
    if corpus == 'tusz':
        return list(CANALES_TCP)
    if corpus == 'chbmit':
        return list(CANALES_COMUNES_CHBMIT) + list(CANALES_EXTRA_CHBMIT)
    raise ValueError(f'Corpus {corpus!r} desconocido.')


def filas_receta(corpus, canales):
    """Qué filas de la lectura ('todos') usa una receta: 'comunes' (16, en el orden de siempre) o 'todos'.

    Ejemplo: filas_receta('tusz', 'comunes') -> [0, 1, ..., 7, 14, ...] (sin la cadena central)
             filas_receta('chbmit', 'todos') -> [0, 1, ..., 17]
    """
    if canales == 'todos':
        return list(range(len(canales_todos(corpus))))
    assert canales == 'comunes', f'canales {canales!r} desconocido: usa comunes o todos'
    return indices_canales('tusz') if corpus == 'tusz' else list(range(len(CANALES_BIPOLARES_COMUNES)))


def nombres_receta(corpus, canales):
    """Los nombres de los canales de una receta, en su orden (para nombrar las medidas)."""
    if canales == 'comunes':
        return list(CANALES_BIPOLARES_COMUNES)
    return canales_todos(corpus)


def bipolares_chbmit(raw, canales):
    """Los canales bipolares pedidos de un EDF de 🧒 CHB-MIT, en VOLTIOS, con NaN en los que no se pueden formar.

    Igual que dataset/chbmit/tramo.py canales_comunes(), pero para cualquier lista de canales y sin parar si falta uno:
        - fichero bipolar (lo normal): cada canal por su nombre limpio (el primero si está repetido);
        - fichero referencial (chb12_27-29): el bipolar se calcula restando electrodos (FZ-CZ = (FZ - ref) - (CZ - ref)).
    Devuelve: (senal (canales x muestras), validos (booleanos)).
    """
    limpios = {}
    for nombre in raw.ch_names:
        limpios.setdefault(limpiar_nombre_canal(nombre), nombre)
    electrodo = {}
    for limpio, original in limpios.items():
        nombre = limpio.rsplit('-', 1)[0] if limpio.endswith(('-CS2', '-REF')) else limpio
        nombre = ERRATAS_NOMBRE.get(nombre, nombre)
        if tipo_canal(nombre) == 'eeg' and '-' not in nombre:
            electrodo[nombre] = original
    filas, validos = [], []
    for canal in canales:
        a, b = canal.split('-')
        if canal in limpios:
            filas.append(raw.get_data(picks=limpios[canal])[0])
            validos.append(True)
        elif a in electrodo and b in electrodo:
            filas.append(raw.get_data(picks=electrodo[a])[0] - raw.get_data(picks=electrodo[b])[0])
            validos.append(True)
        else:
            filas.append(np.full(raw.n_times, np.nan))
            validos.append(False)
    return np.array(filas), np.array(validos)
