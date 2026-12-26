"""Aprender también de los pacientes SIN crisis (F04.17.TUSZ, mejora 3 de la revisión de los agentes, 2026-12-17).

    parametros.py -> cuánta calma se coge de cada paciente y cuánto pesa (fijado ANTES de mirar).
    medidas.py    -> las 160 medidas de XGBoost de TODO el EEG, un clip cada 2 s, guardadas por paciente.
    entrenar.py   -> elegir la calma al azar, entrenar XGBoost con ella y poner nota a todo el EEG.
    red.py        -> lo mismo con la DCRNN (F04.19.TUSZ): sus clips, entrenarla y poner nota a todo el EEG.
"""
