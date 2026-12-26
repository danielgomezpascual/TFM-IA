"""
Cambios en la nota clip a clip antes de aplicar la regla de alarma (F03.08.TUSZ). Todos son CAUSALES.

Motivo para cambiar: que cambie cómo se suaviza la nota, cómo se marcan los artefactos o cómo se calibra el umbral.

Todas reciben los clips ORDENADOS (alarmas.ordenar: por fichero y tiempo) y la nota en ese mismo orden, y devuelven una
nota nueva (array) del mismo tamaño. La regla de alarma de F03.07.TUSZ se aplica después, sin cambios.
"""

import numpy as np
import pandas as pd

from tfm_comun.deteccion.continuo.reducir.parametros import CUANTIL_CALIBRACION, PICO_PLANO_UV


def suavizar(clips, nota, ventana):
    """La media de la nota del clip y los (ventana - 1) anteriores del MISMO fichero (al principio, los que haya).

    En sencillo: un clip suelto con nota alta (un artefacto de 12 s) se diluye entre sus vecinos; una crisis, que
    dura varios clips, sigue alta.
    """
    if ventana <= 1:
        return np.asarray(nota, dtype=np.float32)
    serie = pd.Series(np.asarray(nota, dtype=float))
    return serie.groupby(clips.file.to_numpy()).transform(
        lambda s: s.rolling(ventana, min_periods=1).mean()).to_numpy(np.float32)


def es_artefacto(clips, pico_max_uv, pico_min_uv=PICO_PLANO_UV):
    """True en los clips con un pico de amplitud enorme (artefacto: movimiento, electrodo) o casi planos."""
    pico = clips.pico_uv.to_numpy(dtype=float)
    return (pico > pico_max_uv) | (pico < pico_min_uv)


def sin_artefactos(clips, nota, pico_max_uv, pico_min_uv=PICO_PLANO_UV):
    """La nota, con 0 en los clips con artefacto: esos clips no pueden dar alarma (ni ayudar a darla)."""
    return np.where(es_artefacto(clips, pico_max_uv, pico_min_uv), 0, nota).astype(np.float32)


def tiempo_en_sesion(clips):
    """Segundos desde que empezó la sesión (cada vez que se conecta el EEG) hasta el principio de cada clip.

    Los ficheros de una sesión se ponen uno detrás de otro, en orden de nombre (t000, t001...).
    """
    largo = (clips.clip_desde_s + clips.segundos_validos).groupby(clips.file).max()
    ficheros = clips.drop_duplicates('file')[['session', 'patient', 'file']].assign(largo=lambda d: d.file.map(largo))
    ficheros['sesion'] = ficheros.patient.astype(str) + '/' + ficheros.session.astype(str)
    ficheros['antes'] = ficheros.groupby('sesion').largo.transform(lambda s: s.cumsum() - s)
    return (clips.file.map(ficheros.set_index('file').antes) + clips.clip_desde_s).to_numpy(float)


def calibracion_sesiones(clips, nota, minutos, cuantil=CUANTIL_CALIBRACION):
    """Para cada sesión: lo alta que es su nota "normal" (el cuantil de la nota en sus primeros `minutos`).

    Devuelve: (nivel, en_calibracion): una Serie con el nivel de cada sesión y un array booleano (clips de calibración).
    No usa ninguna etiqueta: solo la nota del propio paciente.
    """
    t = tiempo_en_sesion(clips)
    sesion = (clips.patient.astype(str) + '/' + clips.session.astype(str)).to_numpy()
    en_calibracion = t < minutos * 60
    nivel = pd.Series(np.asarray(nota, dtype=float)[en_calibracion]).groupby(sesion[en_calibracion]).quantile(cuantil)
    return nivel, en_calibracion


def umbral_por_sesion(clips, nota, minutos, nivel_referencia=None, cuantil=CUANTIL_CALIBRACION):
    """La nota, rebajada en cada sesión lo que su calibración está por ENCIMA de lo habitual. Rebajar la nota es lo
    mismo que subirle el umbral a ese paciente.

    En sencillo: si en los primeros minutos (sin crisis, en general) el EEG de un paciente ya da notas altas, sus notas
    altas valen menos. Durante la calibración se usa la nota tal cual (el detector ya funciona).

    Parámetros:
        nivel_referencia: lo habitual (la mediana de los niveles de las sesiones de 🟡 dev). None = calcularlo aquí.
    Devuelve: (nota_nueva, info) con info = {'nivel_referencia', 'subida' (Serie por sesión)}.
    """
    nivel, en_calibracion = calibracion_sesiones(clips, nota, minutos, cuantil)
    if nivel_referencia is None:
        nivel_referencia = float(nivel.median())
    subida = (nivel - nivel_referencia).clip(lower=0)
    sesion = clips.patient.astype(str) + '/' + clips.session.astype(str)
    resta = sesion.map(subida).fillna(0).to_numpy(float)
    nueva = np.where(en_calibracion, nota, np.clip(np.asarray(nota, dtype=float) - resta, 0, 1))
    return nueva.astype(np.float32), {'nivel_referencia': nivel_referencia, 'subida': subida}
