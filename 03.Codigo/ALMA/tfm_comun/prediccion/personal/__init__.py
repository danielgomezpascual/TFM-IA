"""
El modelo personal de la predicción: entrenarlo, guardarlo y usarlo (F03.27.CHB).

Motivo para cambiar: que cambie cómo se organiza esta parte (cada tarea está en su módulo).

    preparar.py   -> de los EDF de un paciente y sus crisis a los minutos con los que aprende la red.
    predictor.py  -> el modelo de UN paciente: entrenarlo, ponerle nota a cada minuto, avisar, guardarlo y leerlo.
    registro.py   -> el fichero de pacientes: entrenar y guardar uno, buscar el suyo (o decir que no tiene) y sus versiones.

Es la receta oficial (GRU de F03.18.CHB, listón 0,8), sin cambiar nada.
"""
