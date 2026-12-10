"""
Pliegues de la rama de las ausencias: uno por paciente con ausencias (se deja fuera uno cada vez).

Motivo para cambiar: que cambie cómo se reparten los pacientes entre los pliegues.

En sencillo: en 🔵 train + 🟡 dev solo hay una docena de pacientes con ausencias. Con los 5 pliegues de F02.03.TUSZ a
algún pliegue le tocaría uno o ninguno, y su cifra saldría muy inestable. Por eso aquí hay un pliegue POR paciente con
ausencias ("dejar fuera uno cada vez"): cada uno se examina con un modelo que aprendió con los otros.
Los pacientes sin ausencias solo aportan negativos (⚡ otras crisis y 💤): se reparten entre los mismos pliegues para que
cada examen tenga también señal de otras personas, y ninguno esté a la vez en el entreno y en el examen.
🟢 eval no tiene pliegue: se guarda para el examen final.
"""

import pandas as pd


def pliegues_ausencias(ausencias_por_paciente, clips_otros_por_paciente):
    """Pliegue (0, 1, 2...) de cada paciente de 🔵 train + 🟡 dev.

    Parámetros:
        ausencias_por_paciente: Serie {paciente con ausencias: nº de ausencias} (solo 🔵 train y 🟡 dev).
        clips_otros_por_paciente: Serie {paciente sin ausencias: nº de clips que aporta} (solo 🔵 train y 🟡 dev).
    Regla (sin azar: sale siempre igual):
        1. Los pacientes con ausencias, de más a menos ausencias, van uno a cada pliegue: 0, 1, 2...
        2. Los demás, de más a menos clips, van cada uno al pliegue que menos clips de "otros" lleva (empate: el de
           número más bajo). Así todos los pliegues reciben parecida cantidad de negativos de otras personas.
    Devuelve: Serie {paciente: pliegue} (nombre 'pliegue').
    """
    con = ausencias_por_paciente.sort_index().sort_values(ascending=False, kind='stable')   # empates: por nombre
    pliegue = {p: k for k, p in enumerate(con.index)}
    n = max(1, len(con))
    carga = [0] * n
    otros = clips_otros_por_paciente.sort_index().sort_values(ascending=False, kind='stable')
    for paciente, clips in otros.items():
        destino = min(range(n), key=lambda k: (carga[k], k))
        pliegue[paciente] = destino
        carga[destino] += int(clips)
    return pd.Series(pliegue, name='pliegue').rename_axis('patient').sort_index()
