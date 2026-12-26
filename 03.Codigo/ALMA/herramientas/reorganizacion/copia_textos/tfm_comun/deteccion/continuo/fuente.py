"""
De dónde salen las notas en continuo de 🟡 dev que usan F03.07.TUSZ y F03.08.TUSZ.

Motivo para cambiar: que cambie qué notebook manda las notas del examen en continuo.

En sencillo: al principio, las notas son las de F03.06.TUSZ (los modelos de F03.02-F03.05). Si F03.10.TUSZ reentrena con
los casi crisis y decide que es mejor, deja sus notas (mismo formato) y apunta su elección. A partir de ahí, F03.07 y
F03.08 leen esas, sin tocar nada: basta con volver a ejecutarlos ("repetir la cadena").
"""

import json

from tfm_comun.entorno.rutas import carpeta_corpus

CARPETA_REENTRENO = '10_reentreno_casi'


def ruta_eleccion_reentreno(corpus='tusz'):
    """outputs/fase_03/<corpus>/10_reentreno_casi/eleccion_<corpus>.json (lo deja F03.10.TUSZ)."""
    return carpeta_corpus(3, corpus) / CARPETA_REENTRENO / f'eleccion_{corpus}.json'


def notas_continuo(corpus='tusz'):
    """(ruta del CSV de notas en continuo de 🟡 dev, de dónde salen).

    Las de F03.10.TUSZ si allí ganó una variante con casi crisis; si no, las de F03.06.TUSZ.
    """
    eleccion = ruta_eleccion_reentreno(corpus)
    if eleccion.exists():
        e = json.loads(eleccion.read_text(encoding='utf-8'))
        if e.get('notas_continuo'):
            return carpeta_corpus(3, corpus) / CARPETA_REENTRENO / e['notas_continuo'], f'F03.10.TUSZ ({e["elegida"]})'
    return carpeta_corpus(3, corpus) / '06_continuo' / f'notas_continuo_{corpus}.csv', 'F03.06.TUSZ'
