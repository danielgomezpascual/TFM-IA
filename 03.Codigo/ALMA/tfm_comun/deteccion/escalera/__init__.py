"""
La escalera de la detección (plan "detectar crisis débiles y cortas", 2026-12-11): cada cambio es un peldaño que se
mide aparte, con 🔵 train + 🟡 dev por pliegues de pacientes, y se queda solo si cumple las reglas fijadas antes.

Motivo para cambiar: que cambien los peldaños o las reglas para quedarse con uno.

    E0 · base                  el modelo de antes (con los clips nuevos de F02.05 y los pesos de F02.06.TUSZ)
    E1 · + lo normal           además, el clip comparado con lo normal de su paciente (F02.05.TUSZ)
    E2 · + copias débiles      además, copias debilitadas de las crisis al entrenar (F02.07)

Módulos:
    parametros.py -> los peldaños y las reglas (X, "8 de 12", semillas), fijados antes de mirar.
    medidas.py    -> (XGBoost) las medidas de la diferencia con lo normal y las de las copias debilitadas.
    examen.py     -> (XGBoost) un examen con la receta de un peldaño.
    reglas.py     -> decidir si un peldaño se queda: mejora en las ausencias y no empeora ningún tipo.
"""
