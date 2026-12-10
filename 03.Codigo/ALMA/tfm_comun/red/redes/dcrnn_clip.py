"""
DCRNN sobre los clips de F02.05 (16 canales comunes), con máscara de relleno y preparada para preentrenar.

Motivo para cambiar: que cambie la arquitectura de la DCRNN de los clips (la de la Fase 3 antigua, con ventanas de
4 s y 22 canales, está en dcrnn.py y no se toca).

Imágenes: fase_03/img/dcrnn_por_dentro.png (la red) y fase_03/img/preentreno_sin_etiquetas.png (el preentreno)

En sencillo (la red de grafos de Tang et al., ICLR 2022):
    - Cada uno de los 16 canales es un NODO y lleva SU propia memoria. En cada segundo, cada canal mezcla su memoria
      con la de sus vecinos del grafo (convolución de difusión: "lo mío + lo de mis vecinos + lo de los vecinos de
      mis vecinos"). El grafo se saca de cada clip: dos canales son vecinos si su actividad se parece (red/grafo.py).
    - Los pesos son los MISMOS para los 16 canales: la red aprende "cómo se comporta un canal y sus vecinos", no
      cada canal por separado. Así tiene menos que memorizar.

Dos piezas separadas, para poder preentrenar (CodificadorDCRNN) y después clasificar (RedDCRNNClip):
    CodificadorDCRNN  -> lee el clip segundo a segundo: la memoria de cada canal tras cada segundo (lote, pasos, 16, memoria).
    RedDCRNNClip      -> codificador + una capa final por canal sobre el ÚLTIMO segundo con señal; la nota es la del
                         canal que más "se enciende" (el máximo), como Tang.
    CabezaSiguiente   -> solo para preentrenar: de la memoria de cada canal tras el segundo t, adivina cuánto cambia
                         su espectro (40 frecuencias) en el segundo t + 1. No necesita etiquetas.
"""

import torch
from torch import nn

from tfm_comun.red.grafo import K_VECINOS, grafo_correlacion, matrices_de_paso
from tfm_comun.red.redes.celda_dcgru import CeldaDCGRU

ARQUITECTURA_DCRNN_CLIP = {'tipo': 'dcrnn_clip', 'memoria': 64, 'capas': 2, 'k_difusion': 2, 'k_vecinos': K_VECINOS,
                           'dropout': 0.3}


def ultimo_real(mascara, pasos, lote, dispositivo):
    """Posición del último segundo con señal de cada clip (sin máscara, el último)."""
    if mascara is None:
        return torch.full((lote,), pasos - 1, device=dispositivo, dtype=torch.long)
    posiciones = torch.arange(pasos, device=dispositivo)[None, :].expand(lote, -1)
    return torch.where(mascara, posiciones, torch.zeros_like(posiciones)).max(dim=1).values


class CodificadorDCRNN(nn.Module):
    """Las capas DCGRU: (lote, pasos, nodos, frecuencias) -> memoria de cada nodo tras cada paso (lote, pasos, nodos, memoria)."""

    def __init__(self, n_frecuencias=40, memoria=64, capas=2, k_difusion=2, k_vecinos=K_VECINOS):
        super().__init__()
        self.memoria, self.k_vecinos = memoria, k_vecinos
        self.celdas = nn.ModuleList([CeldaDCGRU(n_frecuencias if i == 0 else memoria, memoria, k_difusion)
                                     for i in range(capas)])

    def forward(self, x):
        matrices = matrices_de_paso(grafo_correlacion(x, self.k_vecinos))
        lote, pasos, nodos, _ = x.shape
        h = [x.new_zeros(lote, nodos, self.memoria) for _ in self.celdas]
        salidas = []
        for t in range(pasos):
            entrada = x[:, t]
            for i, celda in enumerate(self.celdas):
                h[i] = celda(entrada, h[i], matrices)
                entrada = h[i]
            salidas.append(entrada)
        return torch.stack(salidas, dim=1)


class RedDCRNNClip(nn.Module):
    """DCRNN que pone una nota (logit) a cada clip. Parámetros: los de ARQUITECTURA_DCRNN_CLIP (sin 'tipo')."""

    def __init__(self, n_canales=16, n_frecuencias=40, memoria=64, capas=2, k_difusion=2, k_vecinos=K_VECINOS, dropout=0.3):
        super().__init__()
        self.codificador = CodificadorDCRNN(n_frecuencias, memoria, capas, k_difusion, k_vecinos)
        self.final = nn.Sequential(nn.Dropout(dropout), nn.Linear(memoria, 1))

    def forward(self, x, mascara=None):
        memorias = self.codificador(x)                                       # (lote, pasos, nodos, memoria)
        lote, pasos = x.shape[:2]
        ultimo = ultimo_real(mascara, pasos, lote, x.device)
        por_nodo = self.final(memorias[torch.arange(lote, device=x.device), ultimo]).squeeze(-1)   # (lote, nodos)
        return por_nodo.max(dim=-1).values


class CabezaSiguiente(nn.Module):
    """Preentreno: de la memoria de cada nodo tras el segundo t, cuánto cambia su espectro (40 frecuencias) en t + 1."""

    def __init__(self, memoria=64, n_frecuencias=40):
        super().__init__()
        self.lineal = nn.Linear(memoria, n_frecuencias)

    def forward(self, memorias):
        return self.lineal(memorias)
