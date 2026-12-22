"""
De dónde salen las notas en continuo de 🟡 dev que usan F04.07.TUSZ y F04.08.TUSZ.

Motivo para cambiar: que cambie qué notebook manda las notas del examen en continuo.

Desde el 2026-12-15 F04.06.TUSZ deja dos tablas (un clip cada 2 s): notas_continuo_dev_tusz.csv (🟡 dev, modelos de
🔵 train) y notas_continuo_pliegues_tusz.csv (🔵 train + 🟡 dev, modelos de cada pliegue).

En sencillo: al principio, las notas son las de F04.06.TUSZ (los modelos de F04.02-F04.05). Si F04.10.TUSZ reentrena con
los casi crisis y decide que es mejor, deja sus notas (mismo formato) y apunta su elección. A partir de ahí, F04.07 y
F04.08 leen esas, sin tocar nada: basta con volver a ejecutarlos ("repetir la cadena").
"""

import json

from tfm_comun.entorno.rutas import carpeta_corpus

CARPETA_REENTRENO = '10_reentreno_casi'


def ruta_eleccion_reentreno(corpus='tusz'):
    """outputs/fase_04_deteccion/<corpus>/10_reentreno_casi/eleccion_<corpus>.json (lo deja F04.10.TUSZ)."""
    return carpeta_corpus(4, corpus) / CARPETA_REENTRENO / f'eleccion_{corpus}.json'


def notas_continuo(corpus='tusz'):
    """(ruta del CSV de notas en continuo de 🟡 dev, de dónde salen).

    Las de F04.10.TUSZ si allí ganó una variante con casi crisis; si no, las de F04.06.TUSZ.
    """
    eleccion = ruta_eleccion_reentreno(corpus)
    if eleccion.exists():
        e = json.loads(eleccion.read_text(encoding='utf-8'))
        if e.get('notas_continuo'):
            return carpeta_corpus(4, corpus) / CARPETA_REENTRENO / e['notas_continuo'], f'F04.10.TUSZ ({e["elegida"]})'
    return carpeta_corpus(4, corpus) / '06_continuo' / f'notas_continuo_dev_{corpus}.csv', 'F04.06.TUSZ'


def notas_continuo_pliegues(corpus='tusz'):
    """Ruta del CSV de notas en continuo por pliegues (🔵 train + 🟡 dev, cada paciente con los modelos de su
    pliegue), que deja F04.06.TUSZ desde el examen con salto (2026-12-15)."""
    return carpeta_corpus(4, corpus) / '06_continuo' / f'notas_continuo_pliegues_{corpus}.csv'
