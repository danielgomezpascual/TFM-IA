"""
Contexto largo en la predicción de 🧒 CHB-MIT (F03.13.CHB): ¿ayuda ver los minutos anteriores, y no solo el minuto actual?

Módulos (uno por responsabilidad):
    parametros.py -> las ventanas, las versiones y el listón (fijados ANTES de mirar)
    minutos.py    -> medir un EDF entero minuto a minuto: bandas, sueño y puntas
    puntas.py     -> contar puntas ("chispazos") por minuto y canal
    almacen.py    -> medir todos los EDF y guardarlos, uno por fichero (si se corta, sigue por donde iba)
    historia.py   -> de los minutos a lo que había ANTES de cada clip (últimos 10, 30 y 60 min)
    versiones.py  -> la tabla de medidas que ve XGBoost en cada versión (A, B, C y D)
    controles.py  -> los modelos "tramposos": historia que falta, hora, crisis anterior y sueño
    guarda.py     -> quitar del estudio los clips cuyo contexto pisa el examen
    juzgar.py     -> el resultado con y sin crisis anterior cercana, y la decisión
"""
