"""Comparar las crisis de clasificación con las de la versión anterior (2026-12-04), sin modificarla.

Motivo para cambiar: que cambie qué se compara entre dos versiones de los datos de clasificación.

Para saber si un modelo mejora hay que examinarlo con las MISMAS crisis y los MISMOS pliegues que antes. Si a la vez
cambia el examen, no se sabe si ha mejorado el alumno o si las preguntas eran más fáciles.
"""

import pandas as pd

SPLITS = ['train', 'dev', 'eval']


def comparar_versiones(crisis, anterior):
    """Tabla por partición: crisis antes y ahora, cuántas siguen, cuántas son nuevas y cuántas faltan."""
    filas = {}
    for split in SPLITS:
        ahora = set(crisis[crisis.split == split].crisis_id)
        antes = set(anterior[anterior.split == split].crisis_id)
        filas[split] = {'antes': len(antes), 'ahora': len(ahora), 'siguen': len(antes & ahora),
                        'nuevas': len(ahora - antes), 'faltan': len(antes - ahora)}
    return pd.DataFrame.from_dict(filas, orient='index')


def cambios_en_comunes(crisis, anterior):
    """En las crisis que están en las dos versiones: cuántas cambian de pliegue, de clase o de duración (más de 0,1 s)."""
    columnas = ['crisis_id', 'pliegue', 'clase_tang', 'duracion_s']
    comunes = crisis[columnas].merge(anterior[columnas], on='crisis_id', suffixes=('', '_antes'))
    return {'comunes': len(comunes),
            'cambian de pliegue': int((comunes.pliegue.fillna(-1) != comunes.pliegue_antes.fillna(-1)).sum()),
            'cambian de clase': int((comunes.clase_tang != comunes.clase_tang_antes).sum()),
            'cambian de duración': int(((comunes.duracion_s - comunes.duracion_s_antes).abs() > 0.1).sum())}
