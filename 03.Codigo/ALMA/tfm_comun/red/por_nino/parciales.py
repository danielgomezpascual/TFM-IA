"""
Guardar lo de cada niño en cuanto termina, para poder parar y seguir otro día (F03.07.CHB y siguientes).

Motivo para cambiar: que cambie dónde o cómo se guardan los resultados parciales.

En sencillo: al terminar un niño, sus notas del examen, sus notas de prueba (minirrondas) y su control se guardan en
    parciales/<variante>_<huella>/<niño>_notas.csv, <niño>_internas.csv y <niño>_control.csv
La huella cambia si cambia cualquier cosa que afecte a las notas (ajustes, semillas, minirrondas, preentreno, datos).
Al volver a lanzar el notebook con la misma configuración, los niños que ya tienen sus tres ficheros se leen del disco
y no se vuelven a entrenar. Si se cambia la configuración, la huella es otra y se empieza de cero en otra carpeta
(lo anterior no se borra).
"""

import pandas as pd

PARTES = ('notas', 'internas', 'control')


def carpeta_parciales(ruta_resultados, variante, codigo):
    """parciales/<variante>_<huella>/"""
    return ruta_resultados / 'parciales' / f'{variante}_{codigo}'


def leer_parcial(carpeta, nino):
    """(notas, internas, control) de un niño si están los tres ficheros; si no, None."""
    rutas = [carpeta / f'{nino}_{parte}.csv' for parte in PARTES]
    if not all(r.exists() for r in rutas):
        return None
    return tuple(pd.read_csv(r) for r in rutas)


def guardar_parcial(carpeta, nino, notas, internas, control):
    """Guarda las tres tablas de un niño (el control, el último: así un niño a medias nunca cuenta como hecho)."""
    carpeta.mkdir(parents=True, exist_ok=True)
    for parte, tabla in zip(PARTES, (notas, internas, control)):
        tabla.to_csv(carpeta / f'{nino}_{parte}.csv', index=False)
