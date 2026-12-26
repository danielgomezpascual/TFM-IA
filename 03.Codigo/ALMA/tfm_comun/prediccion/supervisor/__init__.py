"""
F03.23.CHB · El supervisor: un segundo modelo que revisa cada aviso de la GRU y calla los que parecen falsos (🧒 CHB-MIT).

    parametros.py -> qué mira el supervisor, cómo aprende y cuándo se acepta
    medidas.py    -> lo que mira en cada minuto: la forma de la nota y el EEG frente a lo normal del niño
    aprender.py   -> el modelo, que aprende con los avisos de OTROS niños
    comparar.py   -> el supervisor frente a subir el listón, con las mismas falsas alarmas
"""
