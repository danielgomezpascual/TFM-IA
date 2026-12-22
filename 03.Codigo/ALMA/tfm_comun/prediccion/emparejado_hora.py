"""
Elegir el 💤 interictal de ENTRENAMIENTO a las mismas horas del día que el ⏳ preictal (control del sueño).

Motivo para cambiar: que cambie cómo se trocea o se elige el 💤 interictal de entrenamiento.

En sencillo (imagen: fase_02_preparacion/chbmit/img/emparejar_por_hora.png):
    Hay mucho más 💤 que ⏳ (unas 12 veces más). Para entrenar se usa solo una parte del 💤, la misma cantidad
    que de ⏳ (VECES = 1), y se elige A LA MISMA HORA DEL DÍA: si el ⏳ de entrenamiento cae un 30 % de noche,
    el 💤 elegido también. Así el modelo no puede aprender "dormido frente a despierto" en vez de "se acerca
    una crisis" (el atajo del sueño, F02.01.CHB).

    Cómo:
        1. trocear(): el 💤 se parte en piezas de PIEZA_S (5 min), cada una con su hora del día y su franja
           (día o noche, como en hora_del_dia.py).
        2. lejos_del_examen(): se quitan las piezas a menos de la franja de seguridad del examen (rondas.py).
           Se aplica a todo el estudio: al 💤 y también al ⏳ de una crisis muy cercana a la del examen.
        3. elegir_por_franja(): en cada franja se toman tantos minutos de 💤 como de ⏳, repartidos a lo largo
           del tiempo (no todos seguidos). Si en una franja no hay bastante 💤, se toma todo el que hay.

    Para el EXAMEN no se elige nada: se usa todo el 💤 de su bloque, para que las falsas alarmas por hora sean
    las reales.
"""

import numpy as np
import pandas as pd

from tfm_comun.prediccion.hora_del_dia import es_noche

PIEZA_S = 5 * 60        # tamaño de las piezas en que se trocea el 💤 para elegirlo por horas
VECES = 1.0             # minutos de 💤 por cada minuto de ⏳ en el entrenamiento (1 = equilibrado)


def franja(horas):
    """'noche' o 'día' para cada hora del día (decimal, 0-24)."""
    return np.where(es_noche(horas), 'noche', 'día')


def trocear(tramos, pieza_s=PIEZA_S):
    """Parte cada tramo en piezas de pieza_s segundos (la última, más corta), con su hora del día y su franja.

    Devuelve un DataFrame con una fila por pieza: las columnas del tramo (id_tramo, clase...), 'desde_s' y 'hasta_s'
    (segundos dentro del tramo), y ya de la PIEZA: 'inicio_s' y 'fin_s' (dentro del fichero), 't_inicio_s' y
    't_fin_s' (tiempo del paciente), 'duracion_s', 'hora' (= 'hora_inicio') y 'franja'.
    """
    filas = []
    for fila in tramos.itertuples(index=False):
        base = fila._asdict()
        for desde in np.arange(0, fila.duracion_s, pieza_s):
            hasta = min(desde + pieza_s, fila.duracion_s)
            hora = (fila.hora_inicio + desde / 3600) % 24
            filas.append({**base, 'desde_s': float(desde), 'hasta_s': float(hasta),
                          'inicio_s': fila.inicio_s + desde, 'fin_s': fila.inicio_s + hasta,
                          't_inicio_s': fila.t_inicio_s + desde, 't_fin_s': fila.t_inicio_s + hasta,
                          'duracion_s': hasta - desde, 'hora': hora, 'hora_inicio': hora})
    piezas = pd.DataFrame(filas)
    if len(piezas):
        piezas['franja'] = franja(piezas.hora)
    return piezas


def lejos_del_examen(piezas, examen, guarda_s):
    """True para las piezas que están a más de guarda_s de cualquier trozo del examen (en el tiempo del paciente)."""
    lejos = np.ones(len(piezas), dtype=bool)
    for t in examen.itertuples():
        cerca = (piezas.t_fin_s.to_numpy() > t.t_inicio_s - guarda_s) & (piezas.t_inicio_s.to_numpy() < t.t_fin_s + guarda_s)
        lejos &= ~cerca
    return lejos


def minutos_por_franja(tramos):
    """Minutos de los tramos en cada franja (día / noche), repartidos con piezas de 1 min."""
    piezas = trocear(tramos, 60)
    return (piezas.groupby('franja').duracion_s.sum() / 60) if len(piezas) else pd.Series(dtype=float)


def elegir_por_franja(piezas_inter, minutos_pre, veces=VECES):
    """En cada franja, elige piezas de 💤 hasta sumar veces × los minutos de ⏳ de esa franja.

    Las piezas se eligen repartidas a lo largo del tiempo (una de cada tantas, en orden), no las primeras ni al
    azar, para que el 💤 de entrenamiento cubra todo el registro.

    Parámetros:
        piezas_inter: piezas de 💤 disponibles (salida de trocear(), ya sin las cercanas al examen).
        minutos_pre: Serie {franja: minutos de ⏳ de entrenamiento} (minutos_por_franja()).

    Devuelve:
        (piezas elegidas, franjas en las que no había bastante 💤)
    """
    elegidas, cortas = [], []
    for nombre, objetivo_min in minutos_pre.items():
        disponibles = piezas_inter[piezas_inter.franja == nombre].sort_values('t_inicio_s')
        necesarias = int(np.ceil(veces * objetivo_min * 60 / PIEZA_S))
        if necesarias <= 0:
            continue
        if len(disponibles) <= necesarias:
            elegidas.append(disponibles)
            if len(disponibles) < necesarias:
                cortas.append(nombre)
        else:
            posiciones = np.unique(np.linspace(0, len(disponibles) - 1, necesarias).round().astype(int))
            elegidas.append(disponibles.iloc[posiciones])
    resultado = pd.concat(elegidas) if elegidas else piezas_inter.iloc[:0]
    return resultado, cortas
