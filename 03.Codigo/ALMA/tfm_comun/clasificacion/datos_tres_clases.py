"""Lo que dejó el modelo de clasificación definitivo (F04.05.TUSZ, mezcla_3) para usarlo después (F04.07 y F04.08.TUSZ).

Motivo para cambiar: que cambie qué notebook deja el modelo de clasificación o cómo se recupera su receta.

En sencillo: F04.07 y F04.08 no deciden nada del clasificador; usan el de F04.05 tal cual. Aquí se leen sus decisiones
(qué red, qué receta, qué preentreno) de los ficheros de F04.01-F04.05, sin cifras escritas a mano, y se comprueba que
se ejecutaron en orden. Devuelve también la "base de la huella" con la que F04.05 guardó sus notas: con ella, las redes
de cada pliegue que se entrenen ahora llevan exactamente la misma huella que las de F04.05.
"""

import json

import numpy as np
import pandas as pd

from tfm_comun.clasificacion.clases import a_tres_clases, clases_presentes
from tfm_comun.clasificacion.parametros import (ARQUITECTURA_DCRNN_CLASIFICACION, CLASES_3, NORMALIZACION_RED_CLASIFICACION,
                                                PELDANOS_CLASIFICACION, carpeta_datos, carpeta_dcrnn, carpeta_linea_base,
                                                carpeta_tres_clases, ruta_crisis_clasificacion)
from tfm_comun.entorno.rutas import carpeta_corpus
from tfm_comun.red.preentreno_clips.almacen import leer_codificador


def _leer(ruta):
    return json.loads(ruta.read_text(encoding='utf-8'))


def ruta_codificador(corpus='tusz'):
    """El preentreno con normalización global de F03.05.TUSZ (d3), el que usa la red de clasificación preentrenada."""
    return carpeta_corpus(3, corpus) / '05_dcrnn' / 'preentreno_global' / 'codificador_dcrnn_global.pt'


def modelo_definitivo(corpus='tusz'):
    """Todo lo que define el modelo de clasificación de F04.05.TUSZ. Diccionario con:

        crisis_todas   las crisis de F04.01 (todas las particiones), con 3 clases (CT dentro de GN; la de 4 en clase_4)
        crisis         las de 🔵 train + 🟡 dev (con pliegue), con 3 clases: con ellas aprende cada pliegue
        config         {'F04.01': ..., 'F04.02': ..., 'F04.03': ..., 'F04.05': ...} sus configuracion.json
        modelo         'mezcla_3'. red: el peldaño de la red ('c2_preentrenada'). receta, arquitectura: los de la red.
        base_huella    la de F04.05 (para que las redes lleven su misma huella)
        codificador    el estado del preentreno (o None si la red no lo usa)
    """
    config = {'F04.01': _leer(carpeta_datos(corpus) / f'configuracion_{corpus}.json'),
              'F04.02': _leer(carpeta_linea_base(corpus) / f'configuracion_{corpus}.json'),
              'F04.03': _leer(carpeta_dcrnn(corpus) / f'configuracion_{corpus}.json'),
              'F04.05': _leer(carpeta_tres_clases(corpus) / f'configuracion_{corpus}.json')}
    c5 = config['F04.05']
    assert c5.get('notebook') == 'F04.05.TUSZ', \
        f'El configuracion.json de 05_tres_clases dice {c5.get("notebook")!r}: vuelve a ejecutar F04.05.TUSZ (05_tres_clases_tusz.ipynb).'
    for nombre in ('F04.02', 'F04.03'):
        assert config[nombre]['fecha_f0401'] == config['F04.01']['fecha'], f'{nombre} es de otra ejecución de F04.01: repítelo.'
    assert c5['fecha_f0401'] == config['F04.01']['fecha'] and c5['fecha_f0403'] == config['F04.03']['fecha'], \
        'F04.05.TUSZ es de otra ejecución de F04.01 o F04.03: vuelve a ejecutarlo.'
    # 1) Las crisis, con 3 clases
    todas = a_tres_clases(pd.read_csv(ruta_crisis_clasificacion(corpus)))
    crisis = todas[todas.pliegue.notna()].reset_index(drop=True)
    crisis['pliegue'] = crisis.pliegue.astype(int)
    assert clases_presentes(crisis.clase_tang) == CLASES_3 == c5['clases']
    # 2) La red y su receta (las de F04.05)
    red = c5['red']
    receta = PELDANOS_CLASIFICACION[red]
    assert receta == c5['receta_red'], 'La receta de la red no es la que usó F04.05.TUSZ.'
    arquitectura = {**ARQUITECTURA_DCRNN_CLASIFICACION, 'n_clases': len(CLASES_3)}
    assert arquitectura == c5['arquitectura'], 'La arquitectura no es la que usó F04.05.TUSZ.'
    # 3) El preentreno y la base de la huella (igual que en F04.05)
    codificador, huella_preentreno = None, None
    if receta['preentreno']:
        ruta = ruta_codificador(corpus)
        assert ruta.exists(), f'La red {red} usa el preentreno de F03.05.TUSZ y no lo encuentro: {ruta}'
        guardado = leer_codificador(ruta)
        codificador, huella_preentreno = guardado['estado'], guardado['origen'].get('huella')
    base_huella = {'fecha_f0401': config['F04.01']['fecha'], 'origen_medidas': config['F04.02']['origen_medidas'],
                   'preentreno': huella_preentreno, 'normalizacion': NORMALIZACION_RED_CLASIFICACION, 'clases': CLASES_3}
    return {'crisis_todas': todas, 'crisis': crisis, 'config': config, 'modelo': c5['modelo_clasificacion'], 'red': red,
            'receta': receta, 'arquitectura': arquitectura, 'base_huella': base_huella, 'codificador': codificador,
            'peso_red': c5['peso_red'], 'semillas': tuple(c5['semillas'])}


def notas_f0405(corpus, modelo):
    """Las notas de validación cruzada que guardó F04.05.TUSZ para un modelo (x3_xgboost, r3_red o mezcla_3)."""
    notas = pd.read_csv(carpeta_tres_clases(corpus) / f'notas_validacion_{corpus}.csv')
    return notas[notas.modelo == modelo].reset_index(drop=True)


def huellas_f0405(corpus, nombre_red):
    """{pliegue: huella} de las notas de la red que guardó F04.05.TUSZ (redes/<nombre_red>/pliegue_<k>.npz)."""
    carpeta = carpeta_tres_clases(corpus) / 'redes' / nombre_red
    return {int(r.stem.split('_')[-1]): str(np.load(r, allow_pickle=False)['huella']) for r in sorted(carpeta.glob('pliegue_*.npz'))}
