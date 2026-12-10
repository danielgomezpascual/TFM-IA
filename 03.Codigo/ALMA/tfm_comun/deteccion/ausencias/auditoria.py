"""
Auditoría corta de atajos de la rama de las ausencias: ¿algún dato de la grabación delata la ausencia sin mirar el EEG?

Motivo para cambiar: que cambie cómo se mide la fuerza de un atajo.

En sencillo (como en F02.04.TUSZ): un ATAJO es una pista que no es la crisis pero va con ella. Si todos los pacientes
con ausencias se hubieran grabado con el mismo equipo, el modelo podría aprender "este equipo = ausencia" y fallaría con
otros equipos. Para medirlo, se intenta adivinar la clase SOLO con esa variable (montaje, frecuencia original del EDF,
canales que se pudieron formar...), siempre aprendiendo en unos pliegues y examinando en el que queda fuera:

    1. En los pliegues de entreno, qué parte de los clips de cada valor (o de cada franja, si es un número) es ausencia.
    2. En el pliegue de examen, cada clip recibe esa proporción como "nota".
    3. AUROC de esas notas dentro de cada pliegue, y la media de los pliegues. 0,5 = la variable no dice nada;
       cerca de 1 (o de 0) = la delata sola (atajo peligroso).

Se mide frente a todos los negativos y frente al 💤 de los MISMOS pacientes con ausencias: en el segundo caso, la
identidad del paciente no puede ayudar, así que si la variable sigue separando es que cambia dentro de la grabación.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def _franjas(valores, bandas):
    """Parte una variable numérica en `bandas` franjas por cuantiles (texto, para tratarla como categoría)."""
    v = pd.to_numeric(valores, errors='coerce')
    if v.nunique() <= bandas:
        return v.astype(str)
    return pd.qcut(v, bandas, duplicates='drop').astype(str)


def fuerza(valores, positivo, pliegue, numerica, bandas):
    """AUROC de una variable sola para separar positivo (True) de negativo, aprendiendo fuera de cada pliegue.

    Parámetros:
        valores: la variable de cada clip. positivo: True si el clip es 🟩 ausencia. pliegue: el de cada clip.
        numerica: True = se parte en franjas. bandas: cuántas franjas.
    Cómo: en cada pliegue, la AUROC se calcula DENTRO del pliegue (con la proporción aprendida en los otros) y al final
        se hace la media, pesando cada pliegue por sus clips de ausencia. Así no cuenta que un pliegue entero reciba
        una nota más alta que otro (eso no es la variable, es qué paciente se ha dejado fuera).
    Devuelve: (auroc, n_clips). NaN si ningún pliegue tiene de las dos clases.
    """
    x = (_franjas(valores, bandas) if numerica else valores.astype(str)).reset_index(drop=True)
    y = pd.Series(np.asarray(positivo, dtype=float))
    k = pd.Series(np.asarray(pliegue))
    notas, pesos, n = [], [], 0
    for p in k.dropna().unique():
        entreno, examen = k.ne(p) & k.notna(), k.eq(p)
        if y[examen].nunique() < 2 or y[entreno].nunique() < 2:
            continue
        tasa = y[entreno].groupby(x[entreno]).mean()
        nota = x[examen].map(tasa).fillna(y[entreno].mean())
        notas.append(roc_auc_score(y[examen], nota))
        pesos.append(y[examen].sum())
        n += int(examen.sum())
    if not notas:
        return np.nan, 0
    return float(np.average(notas, weights=pesos)), n


def semaforo(auroc, vigilar, peligro):
    """🟢 / 🟡 / 🔴 según la fuerza del atajo (cuánto se aleja de 0,5, en cualquier dirección)."""
    if np.isnan(auroc):
        return '—'
    distancia = abs(auroc - 0.5) + 0.5
    return '🔴 peligro' if distancia >= peligro else '🟡 vigilar' if distancia >= vigilar else '🟢 no delata'


def auditar(clips, variables, vigilar, peligro, bandas):
    """Tabla de atajos: una fila por variable, con su AUROC en las dos comparaciones y su semáforo.

    Parámetros:
        clips: clips de 🔵 train + 🟡 dev con 'clase', 'pliegue', 'tiene_ausencias' y las columnas de `variables`.
        variables: {columna: (qué es, es_numerica)}.
    Comparaciones:
        'frente a todos': 🟩 ausencia frente a ⚡ otras crisis y 💤 de todos los pacientes.
        'frente a su 💤': 🟩 ausencia frente al 💤 de los mismos pacientes con ausencias.
    """
    usar = clips[clips.clase.isin(['ausencia', 'otra_crisis', 'interictal']) & clips.pliegue.notna()]
    comparaciones = {
        'frente a todos': usar,
        'frente a su 💤': usar[usar.tiene_ausencias & usar.clase.isin(['ausencia', 'interictal'])],
    }
    filas = []
    for columna, (que_es, numerica) in variables.items():
        fila = {'variable': columna, 'qué es': que_es}
        for nombre, d in comparaciones.items():
            auroc, _ = fuerza(d[columna], d.clase.eq('ausencia'), d.pliegue, numerica, bandas)
            fila[f'AUROC {nombre}'] = auroc
            fila[f'semáforo {nombre}'] = semaforo(auroc, vigilar, peligro)
        filas.append(fila)
    return pd.DataFrame(filas).set_index('variable')
