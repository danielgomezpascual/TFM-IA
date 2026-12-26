"""Validación cruzada por pliegues de paciente: cada crisis de 🔵 train + 🟡 dev se examina UNA vez.

Motivo para cambiar: que cambie cómo se reparte el entrenamiento y el examen en la clasificación.

En sencillo: hay 5 pliegues (grupos de pacientes, F02.03.TUSZ). Por turnos, se aprende con 4 y se examina el 5.º.
Al final, todas las crisis tienen una nota puesta por un modelo que NUNCA vio a su paciente. Las cifras se calculan
juntando las notas de los 5 turnos (no haciendo la media de 5 cifras: algún pliegue tiene muy pocas crisis de CT).
🟢 eval no entra aquí.
"""

import numpy as np
import pandas as pd

from tfm_comun.clasificacion.modelos import crear, entradas, etiquetas, importancia
from tfm_comun.clasificacion.clases import clases_presentes
from tfm_comun.clasificacion.pesos import pesos_por_clase

COLUMNAS_NOTA = ['modelo', 'pliegue', 'split', 'patient', 'crisis_id', 'tipo', 'clase_tang', 'segundos_validos', 'relleno']


def validacion_cruzada(nombre, crisis, medidas, ajustes, progreso=None):
    """Notas de un modelo para todas las crisis con pliegue.

    Parámetros:
        nombre: el modelo (modelos.py). crisis: crisis_clasificacion_tusz.csv (F04.01), solo las de 🔵 train + 🟡 dev.
        medidas: array (crisis, 160) en el mismo orden que crisis. ajustes: los de XGBoost.
    Devuelve: (notas, info). notas: una fila por crisis con la probabilidad de cada clase y la clase elegida.
        info: por pliegue, con qué se entrenó (para las comprobaciones) y la importancia de cada medida.
    """
    crisis = crisis.reset_index(drop=True)
    x, y, clases = entradas(nombre, crisis, medidas), etiquetas(crisis), clases_presentes(crisis.clase_tang)
    probabilidad = np.full((len(crisis), len(clases)), np.nan, dtype=np.float32)
    info = []
    pliegues = sorted(crisis.pliegue.unique())
    for k in (pliegues if progreso is None else progreso(pliegues, desc=nombre)):
        examen = (crisis.pliegue == k).to_numpy()
        entreno = crisis[~examen]
        pesos = pesos_por_clase(entreno)                          # recalculados con las crisis que entrenan
        modelo = crear(nombre, ajustes)
        modelo.fit(x[~examen], y[~examen], sample_weight=entreno.clase_tang.map(pesos).to_numpy())
        probabilidad[examen] = modelo.predict_proba(x[examen])
        info.append({'pliegue': int(k), 'crisis_entreno': int((~examen).sum()), 'crisis_examen': int(examen.sum()),
                     'clases_entreno': sorted(entreno.clase_tang.unique()),
                     'pacientes_compartidos': len(set(entreno.patient) & set(crisis.patient[examen])),
                     'importancia': importancia(modelo) if hasattr(modelo, 'get_booster') else None})
    notas = crisis.assign(modelo=nombre)[COLUMNAS_NOTA].copy()
    for i, c in enumerate(clases):
        notas[f'prob_{c}'] = probabilidad[:, i]
    notas['prediccion'] = np.array(clases)[np.nanargmax(probabilidad, axis=1)]
    notas['acierto'] = notas.prediccion == notas.clase_tang
    return notas, pd.DataFrame(info)
