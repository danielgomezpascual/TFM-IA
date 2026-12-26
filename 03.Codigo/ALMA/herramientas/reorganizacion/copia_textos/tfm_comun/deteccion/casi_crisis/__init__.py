"""
Los "casi crisis" de 🏥 TUSZ (F03.09.TUSZ y F03.10.TUSZ): EEG que NO es crisis pero el detector confunde con una, para
volver a entrenar los modelos enseñándoles "esto parece una crisis, pero no lo es".

Motivo para cambiar: que cambie cómo se organiza el reentreno con casi crisis (cada parte está en su módulo).

    parametros.py -> qué cuenta como casi crisis (nota mínima, distancia a las crisis, cuántos por paciente) y las
                     variantes del reentreno (cuánto pesa cada casi crisis).
    elegir.py     -> elegir los casi crisis en el EEG continuo de 🔵 train.
    almacen.py    -> guardar sus clips aparte (un .npy por paciente) y volver a leerlos.
    variantes.py  -> qué casi crisis usa cada variante y cuánto pesa cada uno (peso fijo o parte del peso total).
    reparto.py    -> añadirlos al reparto de F02.06.TUSZ como 💤 que entrenan, para que la red los use sin cambios.

Ejemplo cotidiano: a un niño que confunde zorros con perros se le enseñan zorros diciéndole "esto NO es un perro".
Los casi crisis son los zorros: sobre todo EEG lento (delta) que se parece a una crisis.
"""
