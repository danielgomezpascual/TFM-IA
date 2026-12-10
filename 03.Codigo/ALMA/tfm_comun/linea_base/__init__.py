"""
Línea base sin red (F03.02): medidas sencillas de cada clip y un modelo clásico (XGBoost) que aprende con ellas.

Motivo para cambiar: que cambie cómo se resume un clip o cómo se entrena la línea base.

Para qué sirve, en sencillo: antes de montar una red, se mira cuánto se consigue con algo sencillo. Es la nota que
cualquier red tendrá que SUPERAR para que merezca la pena (si una red no gana a esto, no aporta nada).

    clip (60 pasos × 16 canales × 40 frecuencias, de F02.05)
        ──► medidas_clip.py: 160 números (nivel y variación de 5 bandas en 16 canales)
        ──► almacen.py: se calculan UNA vez para todos los clips y se guardan en disco
        ──► por_ronda.py: un XGBoost por ronda de cada niño (🧒 CHB-MIT), que pone una nota (0-1) a cada clip del examen

Las alarmas y la comparación con el azar están en tfm_comun/prediccion/ (alarmas.py, azar_prediccion.py): las
usarán también las redes.

Módulos (uno por responsabilidad):
    parametros.py   -> bandas, medidas, normalizaciones y ajustes de XGBoost (fijados ANTES de ver el examen).
    medidas_clip.py -> de los clips a la tabla de medidas.
    almacen.py      -> calcular las medidas de muchos clips por partes, guardarlas y volver a leerlas.
    por_ronda.py    -> entrenar un modelo por ronda y puntuar su examen; cuánto usa cada medida.
"""
