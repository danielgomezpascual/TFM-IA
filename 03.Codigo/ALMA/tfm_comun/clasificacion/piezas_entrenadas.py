"""Leer de disco las piezas ya entrenadas de F05.08, F05.14 y F05.15 y examinarlas con clips nuevos (F05.16.TUSZ).

Motivo para cambiar: que cambie dónde se guardan esos modelos. Aquí no se entrena ni se sobrescribe nada.
"""

import numpy as np
import torch
from xgboost import XGBClassifier

from tfm_comun.clasificacion import crisis_debiles as DEBILES
from tfm_comun.clasificacion import red_canales as CANALES
from tfm_comun.clasificacion.combinaciones import CLASES
from tfm_comun.clasificacion.modelo_vigente import leer_vigente
from tfm_comun.clasificacion.modelos_pliegue import puntuar, tabla_notas
from tfm_comun.clasificacion.parametros import NORMALIZACION_CLASIFICACION
from tfm_comun.clasificacion.red import RedDCRNNClasificacion
from tfm_comun.entorno.rutas import carpeta_corpus
from tfm_comun.linea_base.medidas_clip import medidas_de_clips


def _redes(ruta, clase, arquitectura, dispositivo):
    g = torch.load(ruta, map_location='cpu', weights_only=True)
    redes = []
    for estado in g['estados']:
        red = clase(**arquitectura).to(dispositivo)
        red.load_state_dict(estado)
        redes.append(red.eval())
    return redes, (g['media'].numpy(), g['desviacion'].numpy())


def leer_todas(clips, lfft, arquitectura, dispositivo, corpus='tusz'):
    """Las seis piezas. clips y lfft: los de aprendizaje de F05.08 (el XGBoost de ahora se rehace con ellos, idéntico)."""
    raiz = carpeta_corpus(5, corpus)
    vigente = leer_vigente(clips, medidas_de_clips(lfft, NORMALIZACION_CLASIFICACION), dispositivo, corpus)
    pliegues = sorted(int(k) for k in clips.pliegue.unique())
    canales = {n: {k: _redes(raiz / '14_red_canales' / 'redes' / f'{n}_pliegue_{k}.pt', CANALES.RedConCanales, arquitectura, dispositivo)
                   for k in pliegues} for n in ('red_gemela', 'red_canales')}
    debiles = {}
    for k in pliegues:
        redes, globales = _redes(raiz / '15_crisis_debiles' / 'modelos' / f'redes_pliegue_{k}.pt', RedDCRNNClasificacion,
                                 {**arquitectura, 'n_frecuencias': 2 * lfft.shape[-1]}, dispositivo)
        xgb = XGBClassifier()
        xgb.load_model(raiz / '15_crisis_debiles' / 'modelos' / f'xgboost_pliegue_{k}.json')
        debiles[k] = {'xgboost': xgb, 'redes': redes, 'globales': globales}
    return {'vigente': vigente, 'canales': canales, 'debiles': debiles}


def examinar_todas(piezas, filas, lfft, normal, dispositivo):
    """{pieza: notas}. A cada crisis la examina el modelo del pliegue que no vio a su paciente."""
    v = piezas['vigente']
    n = puntuar(v['modelos'], filas, medidas_de_clips(lfft, NORMALIZACION_CLASIFICACION), lfft, dispositivo, 'propio', v['nombres'], v['peso_red'], v['segundos_max'])
    salida = {'xgb_actual': n[v['nombres'][0]], 'red_actual': n[v['nombres'][1]]}
    for nombre, redes in piezas['canales'].items():
        salida[nombre] = tabla_notas(filas, CANALES.examinar(redes, filas, lfft, dispositivo)[0], list(CLASES), nombre)
    p_xgb, p_red = DEBILES.examinar(piezas['debiles'], filas, lfft, normal, dispositivo)
    salida['xgb_debiles'], salida['red_debiles'] = tabla_notas(filas, p_xgb, list(CLASES), 'xgboost_debiles'), tabla_notas(filas, p_red, list(CLASES), 'red_debiles')
    for nombre, t in salida.items():
        assert np.array_equal(t.crisis_id.to_numpy(), filas.crisis_id.to_numpy()), f'{nombre}: las crisis no están en orden.'
    return salida
