"""
Las filas de cada examen y de su entrenamiento en 🏥 TUSZ: qué aprende cada modelo y qué se le pregunta.

Motivo para cambiar: que cambie qué particiones o pliegues entrenan y cuáles se examinan.

Tres exámenes (imagen pendiente: fase_04_deteccion/tusz/img/tres_examenes.png):
    'dev'      : aprende con 🔵 train            -> examen en 🟡 dev (sirve para ELEGIR ajustes).
    'eval'     : aprende con 🔵 train + 🟡 dev    -> examen en 🟢 eval (el examen final, una sola vez).
    'pliegue_k': aprende con los otros pliegues de 🔵 train + 🟡 dev -> examen en el pliegue k (F02.03.TUSZ).
                 Cada paciente cae en un solo pliegue: así TODOS los pacientes de 🔵 train y 🟡 dev se examinan una
                 vez con un modelo que no los ha visto. Da más crisis de cada tipo que 🟢 eval (p. ej. 🟩 absz).

Las reglas de cada fila son las de F02.06.TUSZ (red/clips/reparto_final.py):
    ENTRENAR: entrenar y peso_entreno > 0, con peso_entreno y segundos_entreno (recorte del 💤).
    EXAMINAR: usar, todas pesan lo mismo y con segundos_validos (sin recortar: el examen es la vida real).
"""

import numpy as np

from tfm_comun.red.clips.reparto_final import filas_entrenar, filas_examinar, filtrar

EXAMENES_OFICIALES = {
    'dev': {'entrena': ['train'], 'examina': 'dev'},
    'eval': {'entrena': ['train', 'dev'], 'examina': 'eval'},
}


def pliegues(reparto):
    """Los pliegues de F02.03.TUSZ (solo 🔵 train y 🟡 dev; 🟢 eval no tiene)."""
    return sorted(int(k) for k in reparto.pliegue.dropna().unique())


def _entrenar(reparto, con_pesos, **condiciones):
    """Las filas que entrenan. Sin pesos (variante de comparación de F02.06.TUSZ): todas las 'entrenar', peso 1."""
    if con_pesos:
        return filas_entrenar(reparto, **condiciones)
    f = filtrar(reparto[reparto.entrenar], **condiciones)
    return f.assign(peso=1.0, segundos=f.segundos_entreno)


def conjunto(reparto, examen, con_pesos=True):
    """(entreno, examen) de un examen: 'dev', 'eval' o 'pliegue_<k>'. Dos DataFrames con 'peso' y 'segundos'.

    con_pesos=False: la variante sin pesos (cada clip que entrena pesa 1, también los de pacientes con una sola clase).
    """
    if examen in EXAMENES_OFICIALES:
        e = EXAMENES_OFICIALES[examen]
        return _entrenar(reparto, con_pesos, split=e['entrena']), filas_examinar(reparto, split=e['examina'])
    assert examen.startswith('pliegue_'), f'examen {examen!r} desconocido: usa dev, eval o pliegue_<k>'
    k = int(examen.split('_')[1])
    ambos = reparto[reparto.split.isin(['train', 'dev'])]
    entreno = _entrenar(ambos[ambos.pliegue.ne(k)], con_pesos)
    examinar = filas_examinar(ambos[ambos.pliegue.eq(k)])
    return entreno, examinar


def pacientes_compartidos(entreno, examinar):
    """Pacientes que están a la vez en el entrenamiento y en el examen (debe ser 0: sería una fuga)."""
    return sorted(set(entreno.patient) & set(examinar.patient))


def necesita_recorte(filas):
    """Máscara de las filas que entrenan con menos segundos de los que tiene su clip (el 💤 recortado de F02.06)."""
    return (filas.segundos < filas.segundos_validos - 1e-6).to_numpy() if len(filas) else np.zeros(0, bool)
