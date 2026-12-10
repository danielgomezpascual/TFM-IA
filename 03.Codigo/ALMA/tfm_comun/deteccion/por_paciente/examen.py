"""
Las alarmas de una receta, contadas SOLO en las sesiones de examen, y las crisis detectadas según cuántas crisis había
aprendido ya el detector.

Motivo para cambiar: que cambie cómo se cuentan las alarmas del detector por paciente.

Las alarmas salen con la cadena de F03.08.TUSZ (deteccion/continuo/reducir/cadena.py), igual que el detector general.
La diferencia está en la MEMORIA de la retroalimentación (cada falsa alarma sube el umbral del paciente):
    sin memoria -> se recorren solo las sesiones de examen: el umbral empieza de cero en la primera (como F03.08).
    con memoria -> se recorre TODA la historia del paciente en orden; el umbral llega a la primera sesión de examen
                   con lo que ya subió antes (como una app que no se "resetea"). Las alarmas de antes NO se cuentan.
En las dos, las cifras (crisis, falsas alarmas, horas) son solo las de las sesiones de examen.
"""

import numpy as np
import pandas as pd

from tfm_comun.deteccion.continuo.reducir.cadena import generador_con_cambios


def generador_examen(clips, nota, crisis, cambios, ficheros_examen, memoria):
    """Función (umbral, seguidos, fusion_s) -> alarmas en los ficheros de examen.

    Parámetros:
        clips: los clips en continuo de los pacientes del estudio, en orden (alarmas.ordenar()). nota: en ese orden.
        cambios: los de regla_reducida_tusz.json (F03.08.TUSZ). ficheros_examen: los ficheros de las sesiones de examen.
        memoria: True = la retroalimentación recorre toda la historia (ver arriba).
    """
    ficheros_examen = set(ficheros_examen)
    if memoria:
        base, nota_base, crisis_base = clips, np.asarray(nota), crisis
    else:
        m = clips.file.isin(ficheros_examen).to_numpy()
        base, nota_base = clips[m].reset_index(drop=True), np.asarray(nota)[m]
        crisis_base = crisis[crisis.file.isin(ficheros_examen)]
    generar = generador_con_cambios(base, nota_base, crisis_base, cambios)

    def alarmas_examen(umbral, seguidos, fusion_s):
        al = generar(umbral, seguidos, fusion_s)
        return al[al.file.isin(ficheros_examen)].reset_index(drop=True)
    return alarmas_examen


def por_crisis_aprendidas(por_crisis, crisis_examen, planes, tramos=((1, 1), (2, 4), (5, 9), (10, 10_000))):
    """Crisis detectadas según cuántas crisis había aprendido ya el detector de ese paciente.

    Parámetros:
        por_crisis: la tabla por crisis de alarmas.medir() (crisis_id, detectada). crisis_examen: crisis con 'session'.
        planes: sesiones.planes() (patient, session, crisis_aprendidas).
    Devuelve: una fila por tramo (p. ej. '2-4 crisis aprendidas'): crisis, detectadas y %.
    """
    c = crisis_examen.merge(planes[['patient', 'session', 'crisis_aprendidas']], on=['patient', 'session'])
    c = c.merge(por_crisis[['crisis_id', 'detectada']], on='crisis_id')
    filas = []
    for a, b in tramos:
        d = c[(c.crisis_aprendidas >= a) & (c.crisis_aprendidas <= b)]
        nombre = f'{a}' if a == b else (f'{a} o más' if b >= 10_000 else f'{a}-{b}')
        filas.append({'crisis aprendidas': nombre, 'crisis': len(d), 'pacientes': d.patient.nunique(),
                      'detectadas': int(d.detectada.sum()), '% detectadas': 100 * d.detectada.mean() if len(d) else np.nan})
    return pd.DataFrame(filas).set_index('crisis aprendidas')
