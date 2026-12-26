"""
El examen final de la detección en 🏥 TUSZ (F03.12.TUSZ): abrir 🟢 eval UNA sola vez, con todo ya elegido en 🟡 dev.

Motivo para cambiar: que cambie cómo se organiza el examen final (cada parte está en su módulo).

En sencillo: 🟡 dev han sido los exámenes de práctica (F03.02-F03.11.TUSZ); 🟢 eval es el examen final. Antes de abrirlo
se dejan ESCRITOS los papeles de cada detector (cuál da la nota oficial y cuál una nota extra) y sus reglas. Después,
nada se cambia mirando el resultado.

    parametros.py -> la carpeta, los papeles (oficial / extra / referencias) y los límites de falsas alarmas.
    papeles.py    -> el "candado": guardar los papeles antes de abrir y comprobar que no cambian después.
    recetas.py    -> cómo se recuperan la GRU y la DCRNN elegidas (sus carpetas, normalización y ajustes).
    articulos.py  -> los resultados publicados en 🏥 TUSZ con los que se compara el examen final (F03.13.TUSZ).

Los modelos son LOS MISMOS que se evaluaron en 🟡 dev (aprendieron solo con 🔵 train), como en Tang et al. (2022): así la
regla de alarma elegida en 🟡 dev se aplica tal cual (decidido el 2026-12-06).
"""
