"""
Red por niño de 🧒 CHB-MIT: primero una red GENERAL que no ha visto al niño (F03.04.CHB); después, en F03.05.CHB,
esa misma red ajustada a cada niño.

Motivo para cambiar: que cambie cómo se entrenan, se guardan o se puntúan las redes de 🧒 CHB-MIT.

Imagen: fase_03_prediccion/chbmit/img/una_red_por_nino.png

    reparto_final_chbmit.csv (F02.06.CHB)
        ──► datos.py: el estudio de todos los niños, cada clip una vez, con pesos (cada niño igual) y validación
        ──► grupos.py: qué niños examina cada red y con cuáles aprende (nunca con el del examen ni su gemela)
        ──► entrenar.py: entrenar una red general (GRU, red/redes/gru_clip.py) con parada temprana
        ──► almacen_redes.py: guardarla en disco (y reutilizarla si nada ha cambiado)
        ──► notas.py: sus notas en el examen y en el estudio de cada ronda del niño (F03.04.CHB, sin ajustar)
        ──► ajuste.py: la red general afinada con el estudio de cada ronda, y sus minirrondas (F03.05.CHB)
    Las notas pasan después por las mismas alarmas, formas de alarmar y prueba del azar que XGBoost
    (prediccion/alarmas.py, formas_alarma.py, eleccion_alarma.py, azar_prediccion.py).

Módulos (uno por responsabilidad):
    parametros.py     -> red, entrenamiento, semillas, normalización, grupos y ajuste (fijados ANTES de mirar).
    grupos.py         -> repartir los niños entre las redes (chb01 y chb21 juntos).
    datos.py          -> qué clips aprende, valida y puntúa la red general, y cuánto pesa cada uno.
    entrenar.py       -> entrenar una red general y ponerle nota a unos clips.
    almacen_redes.py  -> guardar y volver a cargar las redes.
    notas.py          -> notas del examen y del estudio de cada ronda de un niño (red general, sin ajustar).
    eleccion_config.py -> GRU desde cero con el entrenamiento elegido por niño con sus minirrondas (F03.08.CHB).
    parciales.py      -> guardar cada niño al terminar, para poder parar y seguir otro día.
    ajuste.py         -> afinar la red general a cada niño, ronda a ronda (y la variante desde cero), con minirrondas.
"""
