"""
Las pruebas de la entrada (el notebook 00 de las Fases 3, 4 y 5): ¿el modelo funcionaría mejor viendo más canales o más frecuencias?

Notebooks: F03.00.CHB (predicción, 🧒 CHB-MIT), F04.00.TUSZ (detección, 🏥 TUSZ) y F05.00.TUSZ (clasificación, 🏥 TUSZ).

Hoy la red y XGBoost ven 16 canales y hasta 40 Hz: la limpieza (F02.02) filtra a 0,5-40 Hz y el adaptador (F02.05) se
queda con los 16 canales comunes. Aquí se vuelve a leer el EDF con cuatro recetas (A = la de hoy; B = más frecuencias;
C = más canales; D = las dos cosas) y se repite el XGBoost de cada fase sin cambiar nada más.

Módulos (uno por responsabilidad):
    parametros.py    -> las recetas, las bandas, cómo se leen los EDF y el listón de cada fase (fijados ANTES de mirar)
    canales.py       -> qué canales ve cada receta; los bipolares de 🧒 CHB-MIT que no son de los 16 comunes
    lectura.py       -> leer un trozo de EDF con todos los canales, sin filtrar, a 256 Hz
    filtros.py       -> el filtro de cada banda (los dos que ya existen en el TFM) y las agujas de F02.04.CHB
    medidas.py       -> de un clip a sus medidas (nivel y variación de cada banda y canal, como la línea base)
    inicio_clips.py  -> en qué segundo de su EDF empieza cada clip, y la comprobación de que está bien
    bloques.py       -> qué trozos de cada EDF se leen (los clips cercanos se leen de una vez)
    almacen.py       -> las medidas de las cuatro recetas para muchos clips, por partes y siguiendo donde se quedó
    freno.py         -> si falta algo por medir, el notebook se para antes de entrenar
    prediccion.py    -> el examen de F03.02.CHB con cada receta y su comparación con A
    deteccion.py     -> el XGBoost general por pliegues con cada receta y su comparación con A
    clasificacion.py -> el XGBoost de 3 clases por pliegues con cada receta y su comparación con A
    decision.py      -> con qué receta rehacer (o ninguna)
"""
