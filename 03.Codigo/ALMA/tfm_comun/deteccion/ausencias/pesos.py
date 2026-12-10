"""
Los pesos para aprender: cada GRUPO pesa lo que dice PESO_GRUPOS y, dentro de cada grupo, cada paciente lo mismo.

Motivo para cambiar: que cambie cómo se reparte el peso entre los clips que aprenden.

En sencillo (como un jurado con cuatro bancadas): la bancada de 🟩 ausencia tiene la mitad de los votos; las otras tres
(💤 de los propios pacientes, ⚡ otras crisis, 💤 de los demás) se reparten la otra mitad. Dentro de cada bancada, cada
paciente tiene los mismos votos, y los reparte entre sus clips. Así:
    - las 377 ausencias pesan tanto como los 129.000 negativos juntos;
    - el 💤 de los propios pacientes (el negativo difícil) no queda ahogado por las decenas de miles de otras crisis;
    - ningún paciente acapara el aprendizaje por tener muchos clips.
"""

import numpy as np
import pandas as pd

GRUPOS = ('ausencia', 'interictal_propio', 'otra_crisis', 'interictal_otros')


def grupo(clips):
    """El grupo de aprendizaje de cada clip (None = no aprende: 🚫 excluido)."""
    g = np.select([clips.clase.eq('ausencia'),
                   clips.clase.eq('interictal') & clips.tiene_ausencias,
                   clips.clase.eq('otra_crisis'),
                   clips.clase.eq('interictal') & ~clips.tiene_ausencias],
                  list(GRUPOS), default='')
    return pd.Series(np.where(g == '', None, g), index=clips.index, name='grupo_entreno')


def pesos(filas, peso_grupos):
    """Peso de cada fila que aprende (columnas 'grupo_entreno' y 'patient'), con media 1.

    1. peso = peso del grupo / pacientes del grupo / clips de ese paciente en el grupo (así el reparto es el de
       PESO_GRUPOS y cada paciente pesa lo mismo dentro de su grupo).
    2. Se multiplica todo por el número de filas, para que el peso MEDIO sea 1. No cambia el reparto, pero es
       necesario: XGBoost no hace una pregunta si los clips que separa pesan, en total, menos de 1
       (min_child_weight). Con pesos que sumaran 1 en total, no aprendería nada.
    Un grupo sin ningún clip en este entreno no reparte su peso.
    """
    n_pac = filas.groupby('grupo_entreno').patient.nunique()
    n_clips = filas.groupby(['grupo_entreno', 'patient']).patient.transform('size')
    w = (filas.grupo_entreno.map(peso_grupos) / filas.grupo_entreno.map(n_pac) / n_clips).to_numpy(dtype=float)
    return w * len(w) / w.sum()
