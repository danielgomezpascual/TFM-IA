"""
El sistema que junta los tres modelos del TFM (F07.01): entra un EDF y sale todo lo que se sabe de él.

Motivo para cambiar: que cambie cómo se organiza esta parte (cada tarea está en su módulo).

    lectura.py  -> de qué tipo es el EDF, si están los 16 canales, y su señal limpia (con F02.02 y el adaptador F02.05).
    piezas.py   -> los tres modelos: cada uno contesta por su lectura de siempre o, si el EDF es del otro corpus, por lectura.py.
    avisos.py   -> lo que hay que advertir en cada caso (qué no se ha examinado, qué falta...).
    sistema.py  -> la función: Sistema.analizar(ruta_edf, predecir, detectar, clasificar).
    guardar.py  -> la carpeta de cada ejecución.
    figura.py   -> la señal con los avisos, las crisis y su tipo.

No aprende nada, no cambia ningún modelo y no pone notas.
"""
