"""
F03.22.CHB · CG-MambaNet (Chen et al., arXiv 2606.08226, 2026) en nuestro examen (🧒 CHB-MIT).

    parametros.py -> la receta del artículo, lo que hemos tenido que cambiar o elegir, y cuándo se acepta
    mamba.py      -> un bloque Mamba de ida y vuelta, en PyTorch puro
    red.py        -> la red entera: CNN -> GCN -> Mamba -> BiLSTM -> nota
    minutos.py    -> qué minutos hacen falta, y leer su señal de los EDF
    datos.py      -> de minutos guardados a ventanas de 10 s listas para la red
    entrenar.py   -> la red general (con otros niños), el ajuste a cada niño y las notas
"""
