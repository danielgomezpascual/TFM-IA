"""
CG-MambaNet: de una ventana de 10 s de 16 canales a una nota.

Motivo para cambiar: que cambie la forma de la red.

    señal (16 canales × 10 s × 200)
      -> CNN     busca formas cortas en cada canal, con dos lupas (25 y 75 ms)
      -> GCN     mezcla los canales: aprende sola cuáles hablan entre sí
      -> Mamba   lee los 160 trozos (16 canales × 10 s), de ida y de vuelta
      -> BiLSTM  los resume
      -> nota    un número; con sigmoide, de 0 a 1
Lo que el artículo no dice, elegido aquí: relleno para no cambiar el largo, los trozos se leen canal a canal, la norma antes de cada bloque Mamba,
su activación habitual (SiLU; el artículo escribe sigmoide) y que los pesos de la GCN no sean negativos.
"""

import torch
from torch import nn
from torch.nn import functional as F

from tfm_comun.prediccion.cg_mambanet import parametros as P
from tfm_comun.prediccion.cg_mambanet.mamba import BloqueMamba


class CNN(nn.Module):
    """Sin sesgos salen 928 parámetros, justo los que dice el artículo."""

    def __init__(self, canales, nucleos):
        super().__init__()
        self.ramas = nn.ModuleList([nn.Sequential(nn.Conv1d(canales, canales, k, padding=k // 2, groups=canales, bias=False), nn.BatchNorm1d(canales), nn.ReLU()) for k in nucleos])
        self.junta = nn.Sequential(nn.Conv1d(len(nucleos) * canales, canales, 1, bias=False), nn.BatchNorm1d(canales), nn.ReLU())

    def forward(self, x):                                                      # (lote × trozos, canales, muestras)
        return x + self.junta(torch.cat([r(x) for r in self.ramas], dim=1))


class GCN(nn.Module):
    def __init__(self, canales, dimension, capas):
        super().__init__()
        self.vecinos = nn.Parameter(torch.rand(canales, canales) / canales)
        self.pesos = nn.ModuleList([nn.Linear(dimension, dimension, bias=False) for _ in range(capas)])
        self.norma = nn.LayerNorm(dimension)

    def quien_habla_con_quien(self):
        a = self.vecinos.abs() + torch.eye(len(self.vecinos), device=self.vecinos.device)
        d = a.sum(dim=1).rsqrt()
        return d[:, None] * a * d[None, :]

    def forward(self, x):                                                      # (lote, canales, trozos, dimension)
        a, h = self.quien_habla_con_quien(), x
        for w in self.pesos:
            h = F.relu(torch.einsum('ij,bjsd->bisd', a, w(h)))
        return self.norma(h + x)


class CGMambaNet(nn.Module):
    def __init__(self, bloques, estado, ahorrar_memoria=False):
        super().__init__()
        self.cnn = CNN(P.CANALES, P.NUCLEOS_CNN)
        self.trozos = nn.Linear(P.FS_HZ, P.DIMENSION)
        self.gcn = GCN(P.CANALES, P.DIMENSION, P.CAPAS_GCN)
        self.mamba = nn.ModuleList([BloqueMamba(P.DIMENSION, estado, P.NUCLEO_MAMBA, ahorrar_memoria) for _ in range(bloques)])
        self.lstm = nn.LSTM(P.DIMENSION, P.LSTM_OCULTO, P.LSTM_CAPAS, batch_first=True, bidirectional=True, dropout=P.ABANDONO)
        self.nota = nn.Sequential(nn.Linear(2 * P.LSTM_OCULTO, 64), nn.ReLU(), nn.Dropout(P.ABANDONO), nn.Linear(64, 1))

    def forward(self, x):
        """x: (lote, 16, 2000), ya normalizada. Devuelve la nota sin sigmoide (lote,)."""
        n = len(x)
        x = x.reshape(n, P.CANALES, P.TROZOS, P.FS_HZ)
        x = self.cnn(x.transpose(1, 2).reshape(-1, P.CANALES, P.FS_HZ)).reshape(n, P.TROZOS, P.CANALES, P.FS_HZ).transpose(1, 2)
        x = self.gcn(self.trozos(x)).reshape(n, P.CANALES * P.TROZOS, P.DIMENSION)
        for bloque in self.mamba:
            x = bloque(x)
        with torch.autocast(x.device.type, enabled=False):                     # el resumen, con toda la precisión: la LSTM de la tarjeta puede no aceptar menos
            _, (h, _) = self.lstm(x.float())
            return self.nota(torch.cat([h[-2], h[-1]], dim=1)).squeeze(1)


def crear(tamano=P.TAMANO):
    return CGMambaNet(**P.TAMANOS[tamano])
