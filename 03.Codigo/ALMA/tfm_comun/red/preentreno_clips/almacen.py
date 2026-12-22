"""
Guardar el codificador preentrenado (F02.08) y crear con él las redes de cada niño (F03.07.CHB).

Motivo para cambiar: que cambie dónde se guarda el codificador o cómo se monta una red con él.

En disco: outputs/fase_02_preparacion/comun/08_preentreno_dcrnn/codificador_dcrnn.pt con los pesos del codificador, la arquitectura y
de dónde sale (huella). La cabeza del segundo siguiente no se guarda: para avisar de crisis no sirve.
"""

import copy

import torch

from tfm_comun.entorno.rutas import RUTA_OUTPUTS
from tfm_comun.red.modelo import crear_red
from tfm_comun.red.reproducibilidad import fijar_semillas

RUTA_PREENTRENO = RUTA_OUTPUTS / 'fase_02_preparacion' / 'comun' / '08_preentreno_dcrnn'
RUTA_CODIFICADOR = RUTA_PREENTRENO / 'codificador_dcrnn.pt'


def guardar_codificador(codificador, arquitectura, origen, ruta=RUTA_CODIFICADOR):
    """Guarda los pesos del codificador con su arquitectura y de dónde sale (origen: dict)."""
    ruta.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'estado': {k: v.detach().cpu() for k, v in codificador.state_dict().items()},
                'arquitectura': arquitectura, 'origen': origen}, ruta)
    return ruta


def leer_codificador(ruta=RUTA_CODIFICADOR):
    """Lo guardado por guardar_codificador(). Si falta, dice qué notebook ejecutar."""
    assert ruta.exists(), f'No encuentro {ruta}. Ejecuta antes F02.08 (fase_02_preparacion/08_preentreno_dcrnn.ipynb).'
    return torch.load(ruta, map_location='cpu', weights_only=False)


def crear_partida_dcrnn(dispositivo, guardado=None, n_canales=16, n_frecuencias=40):
    """Una función semilla -> red nueva para empezar a entrenar un niño (ajuste.notas_ajustadas_nino).

    guardado=None: DCRNN desde cero. Con lo de leer_codificador(): DCRNN con el codificador preentrenado y una capa
    final nueva (la que dice "se acerca una crisis", que el preentreno no tiene).
    """
    def partida(semilla):
        fijar_semillas(semilla)
        if guardado is None:
            from tfm_comun.red.redes.dcrnn_clip import ARQUITECTURA_DCRNN_CLIP
            return crear_red(n_canales, n_frecuencias, ARQUITECTURA_DCRNN_CLIP).to(dispositivo)
        red = crear_red(n_canales, n_frecuencias, guardado['arquitectura']).to(dispositivo)
        red.codificador.load_state_dict(copy.deepcopy(guardado['estado']))
        return red
    return partida
