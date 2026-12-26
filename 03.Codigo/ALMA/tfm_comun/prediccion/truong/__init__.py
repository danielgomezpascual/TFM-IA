"""
F03.15.CHB · La red de Truong 2018 con los datos y las rondas del TFM (🧒 CHB-MIT).

    parametros.py  -> la entrada, la red, el entrenamiento, los cuatro modelos y las tres formas de medir
    ventanas.py    -> qué trozos de 30 s se leen de cada EDF y qué canales tiene cada niño
    espectro.py    -> el "dibujo" de cada ventana: tiempo x frecuencia, como en su código
    lectura.py     -> leer los EDF de un niño y dibujar todas sus ventanas
    red.py         -> su red, capa a capa
    estudio.py     -> el estudio como el de Truong: toda la calma de las otras rondas
    entrenar.py    -> cómo aprende y cómo pone nota (99 rondas, guardando cada niño al terminar)
    medir.py       -> contar aciertos y falsas alarmas de tres formas: la del TFM, con calma lejana y la de Truong
Original: Truong et al. 2018, Neural Networks 105, y su código (github.com/NeuroSyd/seizure-prediction-CNN).
"""
