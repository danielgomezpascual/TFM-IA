"""
La red de la rama de las ausencias (F03.17.TUSZ): la DCRNN del detector general, pero sobre los clips de 4 s.

Motivo para cambiar: que cambie cómo se organiza la red de la rama (cada parte está en su módulo).

    parametros.py -> la red, el entrenamiento, la muestra de negativos, la validación y cómo se elige el detector.
    muestra.py    -> qué clips aprenden: todas las ausencias y, del resto, como mucho N por paciente y grupo.
    validacion.py -> qué pacientes se apartan para saber cuándo parar (con ausencias y sin ellas).
    entrenar.py   -> entrenar una red por pliegue y semilla (o leerla si ya está guardada con la misma huella).
    puntuar.py    -> la nota media de las semillas para muchos clips de 4 s, por partes.
    eleccion.py   -> con qué detector de ausencias se queda la rama (XGBoost, red o su mezcla).
"""
