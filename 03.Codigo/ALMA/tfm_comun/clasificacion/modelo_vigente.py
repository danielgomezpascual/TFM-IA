"""El modelo de clasificación vigente (mezcla_3_realista, F05.08.TUSZ), leído de disco SIN volver a entrenar sus redes.

Motivo para cambiar: que cambie cuál es el modelo vigente o dónde está guardado.

Por qué no se relanza F05.08: sus redes partieron de un preentreno que la Fase 4 regeneró después (2026-12-14). Si se
entrenaran otra vez saldría un modelo distinto y se perdería el bueno. Aquí solo se LEE:
    - las redes: las de 08_clips_realistas/modelos_pliegue/, comprobando la huella que apuntó F05.08
    - XGBoost: no se guardó, pero siempre sale igual con los mismos datos. Se vuelve a ajustar en segundos
Si falta algo o la huella no coincide, para: nunca entrena redes ni escribe en la carpeta de F05.08.
"""

import json

import numpy as np
import pandas as pd

from tfm_comun.clasificacion.clases import clases_presentes
from tfm_comun.clasificacion.modelos_pliegue import ModeloPliegue, leer_redes, xgboost_pliegue
from tfm_comun.clasificacion.parametros import (AJUSTES_XGBOOST_CLASIFICACION, carpeta_clips_realistas,
                                                carpeta_tres_clases)


def _leer(ruta):
    return json.loads(ruta.read_text(encoding='utf-8'))


def rutas_vigente(corpus='tusz'):
    """Los ficheros que hacen falta: decisión, redes, clips con los que aprendió, notas guardadas y receta (F05.05)."""
    carpeta = carpeta_clips_realistas(corpus)
    return {'decision': carpeta / f'decision_{corpus}.json',
            'redes': carpeta / 'modelos_pliegue',
            'clips': carpeta / 'clips_desplazados' / f'clips_desplazados_{corpus}.csv',
            'lfft': carpeta / 'clips_desplazados' / f'clips_desplazados_{corpus}.npy',
            'notas': carpeta / f'notas_validacion_{corpus}.csv',
            'receta': carpeta_tres_clases(corpus) / f'configuracion_{corpus}.json'}


def clips_aprendizaje(corpus='tusz'):
    """(tabla, lfft): los clips desplazados con los que aprendió el modelo. 4 por crisis, de 🔵 train y 🟡 dev."""
    rutas = rutas_vigente(corpus)
    tabla, lfft = pd.read_csv(rutas['clips'], low_memory=False), np.load(rutas['lfft'])
    assert len(tabla) == len(lfft), 'La tabla y los clips desplazados no casan: hay que recuperar los de F05.08.TUSZ.'
    tabla['pliegue'] = tabla.pliegue.astype(int)
    return tabla, lfft


def leer_vigente(clips, medidas, dispositivo, corpus='tusz'):
    """El modelo vigente: diccionario con modelos ({pliegue: ModeloPliegue}), nombres, peso_red, segundos_max, info, fecha.

    Parámetros:
        clips: la tabla de clips_aprendizaje(). medidas: sus 160 medidas, en el mismo orden (para XGBoost).
    """
    rutas = rutas_vigente(corpus)
    decision, receta = _leer(rutas['decision']), _leer(rutas['receta'])
    assert decision['fecha_f0405'] == receta['fecha'], 'F05.08.TUSZ y F05.05.TUSZ son de ejecuciones distintas.'
    clases, modelos, filas = clases_presentes(clips.clase_tang), {}, []
    for k in sorted(clips.pliegue.unique()):
        ruta = rutas['redes'] / f'redes_pliegue_{k}.pt'
        leidas = leer_redes(ruta, decision['huellas'][str(k)], receta['arquitectura'], dispositivo)
        assert leidas is not None, f'{ruta.name} no está o no es la red de F05.08.TUSZ: recupera el fichero, no lo reentrenes.'
        redes, globales = leidas
        otros = clips.pliegue != k
        modelos[int(k)] = ModeloPliegue(pliegue=int(k), clases=clases, redes=redes, globales=globales, red_leida=True,
                                        xgboost=xgboost_pliegue(clips, medidas, k, AJUSTES_XGBOOST_CLASIFICACION),
                                        pacientes_entreno=set(clips.patient[otros]))
        filas.append({'pliegue': int(k), 'crisis que aprenden': clips.crisis_original[otros].nunique(),
                      'crisis del pliegue': clips.crisis_original[~otros].nunique(), 'redes leídas': len(redes),
                      'huella': decision['huellas'][str(k)]})
    return {'modelos': modelos, 'nombres': tuple(decision['nombres']), 'peso_red': receta['peso_red'],
            'segundos_max': receta['receta_red']['segundos_max'], 'fecha': decision['fecha'],
            'info': pd.DataFrame(filas).set_index('pliegue')}
