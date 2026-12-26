"""Pasar por 🟢 eval las recetas de F05.29.TUSZ, sin volver a entrenar sus redes (F05.30.TUSZ).

Motivo para cambiar: que cambie cómo se leen los modelos de F05.29 o cómo contestan juntos ante pacientes nuevos.

    leer_redes()        las redes que guardó F05.29. Si falta una o su huella no coincide, PARA: aquí nunca se entrena una red
    xgboost_nuevos()    los XGBoost de la receta nueva. F05.29 no los guardó, pero salen igual con los mismos datos: se ajustan en
                        segundos con el candidato que ya eligió cada pliegue (no se vuelve a elegir)
    propio()            validación cruzada: a cada paciente le contesta quien no lo vio. Solo para comprobar que son los de F05.29
    todos()             pacientes nuevos: contestan los modelos de los 5 pliegues y se hace la media, como en F05.09 y F05.19
"""

import numpy as np
import torch

from tfm_comun.clasificacion.entreno_red import datos_en_memoria, probabilidades
from tfm_comun.clasificacion.receta_xgboost import SEMILLAS, _ajustar
from tfm_comun.clasificacion.red import RedDCRNNClasificacion
from tfm_comun.clasificacion.regla_mejora import CLASES_QUE_DECIDEN
from tfm_comun.clasificacion.validacion_red import huella


def leer_redes(nombre, clips, arquitectura, dispositivo, carpeta, marca):
    """({pliegue: (redes, globales)}, {pliegue: huella}). marca: la misma que en F05.29 (define la receta)."""
    resultado, huellas = {}, {}
    for k in sorted(int(v) for v in clips.pliegue.unique()):
        ruta, codigo = carpeta / f'{nombre}_pliegue_{k}.pt', huella(nombre, marca, k, sorted(clips.crisis_id))
        assert ruta.exists(), f'Falta {ruta.name}: es de F05.29.TUSZ.'
        guardado = torch.load(ruta, map_location='cpu', weights_only=True)
        assert guardado['huella'] == codigo, f'{ruta.name} no es la red de F05.29.TUSZ con estos datos y ajustes. No se sigue.'
        redes = []
        for estado in guardado['estados']:
            red = RedDCRNNClasificacion(**arquitectura).to(dispositivo)
            red.load_state_dict(estado)
            redes.append(red.eval())
        resultado[k], huellas[str(k)] = (redes, (guardado['media'].numpy(), guardado['desviacion'].numpy())), codigo
    return resultado, huellas


def xgboost_nuevos(clips, x, elegidos, avisar=None):
    """{pliegue: [un XGBoost por semilla]}. elegidos: {pliegue: (árbol, reparto)}, los de F05.29."""
    sirve, modelos = clips.clase_tang.isin(CLASES_QUE_DECIDEN).to_numpy(), {}
    for k, candidato in elegidos.items():
        a = sirve & (clips.pliegue != k).to_numpy()
        modelos[k] = []
        for semilla in SEMILLAS:
            modelos[k].append(_ajustar(clips[a], x[a], *candidato, semilla))
            if avisar:
                avisar()
    return modelos


def _pregunta(modelo, clips, entrada, dispositivo):
    """(clips, clases). modelo: lista de XGBoost (entrada = las 160 medidas) o (redes, globales) (entrada = la log-FFT)."""
    if isinstance(modelo, list):
        return np.mean([m.predict_proba(entrada) for m in modelo], axis=0)
    redes, globales = modelo
    datos = datos_en_memoria(entrada, clips.assign(peso_clase=1.0).reset_index(drop=True), dispositivo, globales)
    return np.mean([probabilidades(red, datos, np.arange(len(clips))) for red in redes], axis=0)


def propio(modelos, clips, entrada, dispositivo=None):
    p = None
    for k, m in modelos.items():
        suyos = (clips.pliegue == k).to_numpy()
        q = _pregunta(m, clips[suyos], entrada[suyos], dispositivo)
        p = np.full((len(clips), q.shape[1]), np.nan) if p is None else p
        p[suyos] = q
    return p


def todos(modelos, clips, entrada, dispositivo=None):
    return np.mean([_pregunta(m, clips, entrada, dispositivo) for m in modelos.values()], axis=0)
