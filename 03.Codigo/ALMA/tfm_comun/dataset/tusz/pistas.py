"""Pistas de 🏥 TUSZ para la auditoría de atajos (F02.04.TUSZ): qué se vigila y cómo se calcula para cada pieza.

Motivo para cambiar: que cambien las pistas que se vigilan en TUSZ o cómo se calculan.

Una PISTA es un dato que acompaña a la señal sin ser el cerebro (el equipo, el minuto del fichero...). Si una
pista separa ⚡ ictal de 💤 interictal, la red podría acertar mirándola a ella y no a la crisis: es un ATAJO.

Todo trabaja con tablas (no se lee la señal): tarda segundos.

Imagen: fase_02_preparacion/tusz/img/que_es_un_atajo.png
"""

import numpy as np
import pandas as pd


# ── Las pistas que se vigilan ──────────────────────────────────────────────────────────────────────
# nombre -> (qué es, cómo podría colarse en el modelo, tipo, ¿la red la ve directamente en la señal?)
PISTAS_TUSZ = {
    'canales_a_cero': ('Canales TCP a 0 porque al EDF le faltan A1/A2 (montaje 03_tcp_ar_a)',
                       'La red VE dos filas planas: si salen más en una clase, es una pista gratis',
                       'numerica', True),
    'montaje': ('Montaje original del EDF (01_tcp_ar, 02_tcp_le, 03_tcp_ar_a)',
                'Cada referencia deja una "huella" algo distinta aunque se pase todo a TCP',
                'categorica', True),
    'fs_original_hz': ('Frecuencia de muestreo original del equipo (250, 256, 400, 512, 1000 Hz)',
                       'Equipo distinto = ruido y filtros distintos, aunque se remuestree a 256 Hz',
                       'categorica', True),
    'minuto_en_fichero': ('Minuto del fichero EDF en el que empieza la pieza',
                          'Si las crisis salen siempre al principio del fichero y ahí el EEG es distinto (p. ej. aún '
                          'colocando electrodos), la red podría notarlo',
                          'numerica', False),
    'duracion_fichero_min': ('Duración total del fichero EDF (min)',
                             'Ficheros largos y cortos se graban en situaciones distintas (rutina frente a UCI)',
                             'numerica', False),
    'fichero_con_crisis': ('1 si la pieza sale de un fichero que tiene alguna crisis, 0 si no',
                           'Un día con crisis puede ser distinto (sueño, medicación, UCI) aunque la pieza esté lejos de ella',
                           'numerica', False),
}

# Nivel de señal: se mide, pero NO es un atajo. Una crisis cambia la amplitud de verdad: es justo lo que la red
# tiene que aprender. Se enseña solo como información (y para saber cuánto pesa la normalización de F02.05).
NIVEL_SENAL = 'nivel_senal_uv'

# ── Resolución de la posición en el fichero ──────────────────────────────────────────────────────────
# El minuto se redondea a 30 s: el segundo exacto delata cómo se cortó la pieza (el 💤 se corta desde el inicio de
# su tramo; el ⚡ desde el inicio de la crisis), algo que la red no ve. A 30 s solo queda en qué parte del fichero está.
RESOLUCION_POSICION_S = 30

# Tamaño de las piezas: el 💤 ya viene en piezas de 1 min (F02.03.TUSZ); el ⚡ se parte igual. Así cada pieza vale
# lo mismo (≈ 1 min de señal) y una crisis larga pesa más que una corta, como pasará con los clips de la red.
PIEZA_S = 60


def partir_ictal(particiones, pieza_s=PIEZA_S):
    """Parte cada tramo ⚡ ictal en piezas de `pieza_s` segundos (la última, más corta); el 💤 se deja como está.

    Por qué: en particiones_tusz.csv el ⚡ va entero (una crisis = una fila, de 10 s a varios minutos) y el 💤 en
    piezas de 1 min. Contar filas daría el mismo peso a una crisis de 10 s que a una de 5 min.
    Columnas: las de particiones; en el ⚡ se rehacen desde_s, hasta_s, inicio_s (inicio de la pieza en el EDF) y duracion_s.
    Ejemplo: una crisis de 150 s -> tres piezas de 60, 60 y 30 s.
    """
    ictal = particiones[particiones.clase == 'ictal']
    resto = particiones[particiones.clase != 'ictal']
    filas = []
    for t in ictal.itertuples(index=False):
        base = t._asdict()
        desplazamiento = t.desde_s if pd.notna(t.desde_s) else 0.0     # el ⚡ puede empezar algo después del inicio de su .npy
        for desde in np.arange(0, t.duracion_s, pieza_s):
            hasta = min(desde + pieza_s, t.duracion_s)
            filas.append({**base, 'desde_s': float(desplazamiento + desde), 'hasta_s': float(desplazamiento + hasta),
                          'inicio_s': t.inicio_s + desde, 'duracion_s': float(hasta - desde)})
    return pd.concat([resto, pd.DataFrame(filas, columns=particiones.columns)], ignore_index=True)


def piezas_con_pistas(particiones, senales, edfs, pieza_s=PIEZA_S):
    """Una fila por pieza (⚡ partido en piezas + 💤 de F02.03.TUSZ) con sus pistas (PISTAS_TUSZ) y el nivel de señal.

    Parámetros:
        particiones: particiones_tusz.csv (F02.03.TUSZ).
        senales: senales_tusz.csv (F02.02.TUSZ), leída con dtype={'mascara_canales': str}.
        edfs: edfs_tusz.csv (F01.01.TUSZ), con edf_dur_s.
    Qué calcula:
        canales_a_cero       = ceros de mascara_canales del tramo
        montaje, fs_original_hz (del tramo)
        minuto_en_fichero    = inicio de la pieza en el EDF, redondeado hacia abajo a 30 s, en minutos
        duracion_fichero_min = duración del EDF / 60
        fichero_con_crisis   = 0 si el tramo sale de un 'fichero_sin_crisis', 1 si no
        nivel_senal_uv       = desviacion_mediana_uv del tramo (información, no pista)
        etiqueta             = 1 ⚡ ictal, 0 💤 interictal
    Comprueba que ninguna pieza se queda sin tramo o sin fichero (si no, para con un error).
    """
    piezas = partir_ictal(particiones, pieza_s)
    tramos = senales[['id_tramo', 'montage', 'fs_original', 'mascara_canales', 'origen', 'desviacion_mediana_uv']]
    v = piezas.merge(tramos, on='id_tramo', how='left', validate='many_to_one')
    v = v.merge(edfs[['file', 'edf_dur_s']], on='file', how='left', validate='many_to_one')
    faltan = v[['montage', 'edf_dur_s']].isna().any(axis=1)
    assert not faltan.any(), f'🔴 {int(faltan.sum())} piezas sin tramo en senales_tusz.csv o sin fichero en edfs_tusz.csv.'

    mascara = v.mascara_canales.astype(str)
    assert mascara.str.fullmatch(r'[01]+').all(), \
        "🔴 mascara_canales no es texto de 0 y 1: lee senales_tusz.csv con dtype={'mascara_canales': str}."
    v['canales_a_cero'] = mascara.str.count('0')
    v['montaje'] = v.montage
    v['fs_original_hz'] = v.fs_original.round().astype(int)
    v['minuto_en_fichero'] = np.floor(v.inicio_s / RESOLUCION_POSICION_S) * RESOLUCION_POSICION_S / 60
    v['duracion_fichero_min'] = v.edf_dur_s / 60
    v['fichero_con_crisis'] = (v.origen != 'fichero_sin_crisis').astype(int)
    v[NIVEL_SENAL] = v.desviacion_mediana_uv
    v['etiqueta'] = (v.clase == 'ictal').astype(int)
    return v.drop(columns=['montage', 'fs_original', 'mascara_canales', 'desviacion_mediana_uv', 'edf_dur_s'])
