"""
Preentreno SIN ETIQUETAS de la DCRNN de los clips (F02.08, común): aprender cómo se mueve el EEG adivinando el
segundo siguiente, con clips de 🏥 TUSZ 🔵 train. Lo usa 🧒 CHB-MIT (F03.07.CHB) y lo podrá usar 🏥 TUSZ.

Motivo para cambiar: que cambie con qué clips o cómo se preentrena, o cómo se guarda y se reutiliza el codificador.

Imagen: fase_03/img/preentreno_sin_etiquetas.png

    reparto_final_tusz.csv (F02.06.TUSZ), solo 🔵 train
        ──► muestra.py: unos miles de clips, con tope por paciente; unos pacientes para aprender y otros para validar
        ──► perdida.py: lo que se equivoca al adivinar el segundo siguiente (y la referencia "copiar el segundo actual")
        ──► entrenar.py: entrenar el codificador DCRNN con parada temprana
        ──► almacen.py: guardar el codificador y crear, a partir de él, las redes de cada niño (F03.07.CHB)

Módulos (uno por responsabilidad):
    parametros.py -> cuántos clips, de dónde, red y entrenamiento (fijados antes de mirar).
    muestra.py    -> qué clips se usan y qué pacientes validan.
    perdida.py    -> la pérdida del segundo siguiente y la referencia de copiar.
    entrenar.py   -> el bucle de preentreno.
    almacen.py    -> guardar/cargar el codificador y crear redes con él.
    con_normalizacion.py -> repetir el preentreno con la normalización global y guardarlo aparte (F04.05.TUSZ).
    con_entrada_doble.py -> repetirlo para 🏥 TUSZ con la entrada doble (EEG + EEG − lo normal, F02.05.TUSZ), aparte.
"""
