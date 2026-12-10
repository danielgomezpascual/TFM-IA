"""La DCRNN de clasificación: el codificador de la detección y una salida de 4 clases.

Motivo para cambiar: que cambie la arquitectura de la red de clasificación.

En sencillo (Tang et al., 2022, clasificación):
    1. El codificador DCRNN (red/redes/dcrnn_clip.py, el mismo de F03.05.TUSZ) lee el clip segundo a segundo; cada
       canal lleva su memoria y la mezcla con la de sus vecinos del grafo.
    2. Se toma la memoria de cada canal en el ÚLTIMO segundo con señal (el relleno no cuenta).
    3. De los 16 canales, se queda con el valor más alto de cada número de la memoria (máximo): "lo más llamativo
       que ha pasado en algún canal".
    4. Una capa final convierte eso en 4 notas (una por clase). La más alta es la clase elegida.
       Con 3 clases (F04.05.TUSZ), la arquitectura lleva n_clases = 3 y salen 3 notas.
"""

import copy

import torch
from torch import nn

from tfm_comun.red.grafo import K_VECINOS
from tfm_comun.red.redes.dcrnn_clip import CodificadorDCRNN, ultimo_real
from tfm_comun.red.reproducibilidad import fijar_semillas


class RedDCRNNClasificacion(nn.Module):
    """DCRNN que da 4 notas (logits) por clip: (lote, pasos, 16, 40) -> (lote, 4)."""

    def __init__(self, n_clases=4, n_frecuencias=40, memoria=64, capas=2, k_difusion=2, k_vecinos=K_VECINOS, dropout=0.5):
        super().__init__()
        self.codificador = CodificadorDCRNN(n_frecuencias, memoria, capas, k_difusion, k_vecinos)
        self.final = nn.Sequential(nn.Dropout(dropout), nn.Linear(memoria, n_clases))

    def forward(self, x, mascara=None):
        memorias = self.codificador(x)                                         # (lote, pasos, nodos, memoria)
        lote, pasos = x.shape[:2]
        ultimo = ultimo_real(mascara, pasos, lote, x.device)
        en_el_ultimo = memorias[torch.arange(lote, device=x.device), ultimo]    # (lote, nodos, memoria)
        return self.final(en_el_ultimo.max(dim=1).values)                     # (lote, 4)


def crear_red(arquitectura, semilla, dispositivo, codificador=None):
    """Una red nueva con su semilla. codificador: estado guardado del preentreno (leer_codificador()['estado'])."""
    fijar_semillas(semilla)
    red = RedDCRNNClasificacion(**arquitectura).to(dispositivo)
    if codificador is not None:
        red.codificador.load_state_dict(copy.deepcopy(codificador))
    return red


def contar_parametros(red):
    """Cuántos números aprende la red."""
    return sum(p.numel() for p in red.parameters() if p.requires_grad)
