"""Medidas nuevas para XGBoost: ritmo y evolución (F04.18.TUSZ, sale del debate de los dos agentes, 2026-12-17).

    parametros.py -> qué se mide y cuándo vale (fijado ANTES de mirar).
    ventanas.py   -> el ritmo de cada ventana de 4 s: frecuencia, regularidad y amplitud.
    medidas.py    -> las seis familias de medidas de un clip, a partir de lo anterior.
    recorrer.py   -> una pasada por todos los EDF, guardando el ritmo y las medidas de los clips que entrenan.
    entrenar.py   -> el XGBoost con las medidas nuevas y su nota en todo el EEG.
    juzgar.py     -> comparar con las mismas falsas alarmas y ver si depende de un solo paciente.
"""
