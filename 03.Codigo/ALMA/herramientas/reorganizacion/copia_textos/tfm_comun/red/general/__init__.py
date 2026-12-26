"""
Red general de detección en 🏥 TUSZ (F03.03.TUSZ y siguientes): UNA red para todos los pacientes que dice, de cada
clip de 12 s, si es ⚡ ictal o 💤 interictal. Los mismos exámenes que la línea base (deteccion/conjuntos.py).

Motivo para cambiar: que cambie cómo se entrena, se guarda o se puntúa la red general de 🏥 TUSZ.

    reparto_final_tusz.csv (F02.06.TUSZ)
        ──► deteccion/conjuntos.py: qué filas entrenan y cuáles se examinan (los mismos que XGBoost en F03.02.TUSZ)
        ──► validacion.py: apartar unos pacientes del entrenamiento para saber cuándo parar
        ──► entrenar.py: entrenar la red (GRU u otra de red/modelo.py) con parada temprana
        ──► (red/por_nino/almacen_redes.py: guardarla y reutilizarla si nada ha cambiado)
        ──► puntuar.py: la nota de cada clip del examen, leyendo los clips por partes (son cientos de miles)
        ──► examen.py: todo junto para un examen ('dev', 'eval' o 'pliegue_<k>'), con varias semillas
    Las notas salen con el mismo formato que las de XGBoost: se miden con deteccion/metricas.py y por_grupos.py.

Módulos (uno por responsabilidad):
    parametros.py -> red, entrenamiento, semillas, normalización, validación y los peldaños de la GRU (F03.04.TUSZ)
                     y de la DCRNN (F03.05.TUSZ), fijados ANTES de mirar 🟢 eval.
    validacion.py -> los pacientes que validan (para parar a tiempo) y los que aprenden.
    entrenar.py   -> entrenar una red con parada temprana sobre la AUC de validación.
    puntuar.py    -> notas de muchos clips por partes, con la media de varias redes (semillas).
    examen.py     -> un examen entero: elegir filas, entrenar (o leer) cada semilla y poner nota.
    medias_paciente.py -> la media de cada paciente con su examen natural, para la normalización 'paciente' (F03.05.TUSZ).
    fuga_preentreno.py -> los pacientes que ya vio el preentreno de F03.06, para la cifra de control (F03.05.TUSZ).
"""
