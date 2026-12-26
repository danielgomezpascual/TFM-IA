"""
Las ausencias DIFÍCILES (F03.20.TUSZ): análisis exploratorio, hecho DESPUÉS del examen final en 🟢 eval (F03.19.TUSZ).

Motivo para cambiar: que cambie cómo se intenta detectar las ausencias débiles y cortas (cada parte en su módulo).

En sencillo: en 🟢 eval, las 49 ausencias de aaaaafcf eran más débiles (el ritmo de 3 Hz subía ~4 veces, frente a ~10 en
las de entrenamiento), más cortas (~5 s frente a ~11 s) y sobre un fondo parecido. Aquí se prueban dos ideas:

    parametros.py  -> las variantes que se prueban y sus ajustes.
    calibracion.py -> "cada paciente frente a sí mismo": a las medidas de cada clip se les resta lo NORMAL de su sesión
                      (la mediana de todos sus clips, sin mirar etiquetas).
    debilitar.py   -> enseñar ausencias "débiles": copias de las ausencias de entrenamiento con el cambio respecto al
                      fondo reducido (como si la punta-onda fuera más floja).
"""
