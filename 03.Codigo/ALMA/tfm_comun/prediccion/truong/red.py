"""
La red de Truong 2018, capa a capa, pasada de Keras a PyTorch.

Motivo para cambiar: que se corrija alguna capa respecto a su código (models/cnn.py).

En sencillo: tres filtros seguidos buscan dibujos cada vez más grandes en el mapa de tiempo y frecuencia (como quien busca bordes,
luego formas y luego objetos en una foto). Al final, dos capas deciden: ¿calma o antes de una crisis?
"""

import torch
from torch import nn


class RedTruong(nn.Module):
    """Entrada: (ventanas, canales, 59, 114). Salida: (ventanas, 2), antes del softmax."""

    def __init__(self, n_canales, columnas=59, frecuencias=114):
        super().__init__()
        norma = {'eps': 1e-3, 'momentum': 0.01}                  # los valores de Keras 2.0.6 (allí, momentum = 0,99)
        self.dibujos = nn.Sequential(
            nn.BatchNorm2d(n_canales, **norma),
            nn.Conv2d(n_canales, 16, 5, stride=2), nn.ReLU(), nn.MaxPool2d(2, ceil_mode=True),
            nn.BatchNorm2d(16, **norma), nn.Conv2d(16, 32, 3), nn.ReLU(), nn.MaxPool2d(2),
            nn.BatchNorm2d(32, **norma), nn.Conv2d(32, 64, 3), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten())
        with torch.no_grad():
            self.dibujos.eval()
            n = self.dibujos(torch.zeros(1, n_canales, columnas, frecuencias)).shape[1]
        self.decide = nn.Sequential(nn.Dropout(0.5), nn.Linear(n, 128), nn.Sigmoid(), nn.Dropout(0.5), nn.Linear(128, 2))
        for capa in self.modules():
            if isinstance(capa, (nn.Conv2d, nn.Linear)):         # el arranque de Keras
                nn.init.xavier_uniform_(capa.weight)
                nn.init.zeros_(capa.bias)
        self.train()

    def forward(self, x):
        return self.decide(self.dibujos(x))


def n_parametros(red):
    """Cuántos números aprende la red."""
    return sum(p.numel() for p in red.parameters() if p.requires_grad)
