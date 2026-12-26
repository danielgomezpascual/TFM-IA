"""
F03.17.CHB · Un examen justo y una entrada mejor para la predicción (🧒 CHB-MIT).

    parametros.py  -> el examen, qué es "lo normal", los modelos, los controles y el listón
    examen.py      -> cada crisis limpia contra la calma de sus horas de alrededor
    normal.py      -> lo normal de las últimas horas, y restarlo (a las medidas de XGBoost y a los clips de la GRU)
    controles.py   -> los dos modelos sin EEG: el momento de la grabación y cuánta historia hay
    red_gru.py     -> la GRU de F03.05.CHB con mucha más calma, guardando cada niño al terminar
    juzgar.py      -> la AUC por crisis, las comparaciones niño a niño y el veredicto
"""
