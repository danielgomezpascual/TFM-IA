"""
Un bloque Mamba de ida y vuelta, en PyTorch puro (la librería oficial solo funciona en Linux).

Motivo para cambiar: que cambie cómo recuerda la red a lo largo de la secuencia.

En sencillo: Mamba lee una secuencia de trozos y lleva una libreta (el ESTADO). En cada trozo decide cuánto borra de la libreta y cuánto apunta,
y esa decisión depende de lo que acaba de leer. De ida y vuelta: dos lecturas, una hacia delante y otra hacia atrás.
    h[t] = a[t] · h[t-1] + b[t]        a = cuánto se conserva (0-1) · b = lo que se apunta
"""

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


class Recorrido(torch.autograd.Function):
    """h[t] = a[t]·h[t-1] + b[t], con h[-1] = 0. a, b: (pasos, ...).

    La vuelta atrás se escribe a mano (el mismo recorrido, al revés): PyTorch solo tiene que guardar a y h, y no cada paso intermedio.
    """

    @staticmethod
    def forward(ctx, a, b):
        h, previo = torch.empty_like(b), torch.zeros_like(b[0])
        for t in range(len(b)):
            previo = torch.addcmul(b[t], a[t], previo, out=h[t])
        ctx.save_for_backward(a, h)
        return h

    @staticmethod
    def backward(ctx, grad):
        a, h = ctx.saved_tensors
        grad_b, siguiente = torch.empty_like(grad), torch.zeros_like(grad[0])
        for t in range(len(grad) - 1, -1, -1):
            siguiente = torch.add(grad[t], siguiente, out=grad_b[t])
            siguiente = siguiente * a[t]                                       # lo que llega al paso anterior
        grad_a = torch.zeros_like(grad_b)
        grad_a[1:] = grad_b[1:] * h[:-1]
        return grad_a, grad_b


class Lectura(nn.Module):
    """Una lectura en un sentido: de (lote, pasos, dimension) a los a, b y c de la libreta."""

    def __init__(self, dimension, estado, nucleo):
        super().__init__()
        self.nucleo, self.rango = nucleo, math.ceil(dimension / 16)
        self.entrada = nn.Linear(dimension, 2 * dimension)
        self.conv = nn.Conv1d(dimension, dimension, nucleo, groups=dimension)
        self.a_delta_b_c = nn.Linear(dimension, self.rango + 2 * estado, bias=False)
        self.delta = nn.Linear(self.rango, dimension)
        self.a_log = nn.Parameter(torch.log(torch.arange(1, estado + 1, dtype=torch.float32)).repeat(dimension, 1))
        self.atajo = nn.Parameter(torch.ones(dimension))
        with torch.no_grad():                                                  # al empezar, memorias cortas y largas (como el Mamba original)
            paso = torch.exp(torch.rand(dimension) * (math.log(0.1) - math.log(0.001)) + math.log(0.001))
            self.delta.bias.copy_(paso + torch.log(-torch.expm1(-paso)))

    def forward(self, x):
        x, puerta = self.entrada(x).chunk(2, dim=-1)
        x = F.silu(self.conv(F.pad(x.transpose(1, 2), (self.nucleo - 1, 0))).transpose(1, 2))
        with torch.autocast(x.device.type, enabled=False):                     # la libreta, con toda la precisión
            x = x.float()
            estado = self.a_log.shape[1]
            d, b, c = self.a_delta_b_c(x).split([self.rango, estado, estado], dim=-1)
            delta = F.softplus(self.delta(d)).unsqueeze(-1)                    # (lote, pasos, dimension, 1)
            conserva = torch.exp(-delta * torch.exp(self.a_log))
            apunta = delta * b.unsqueeze(2) * x.unsqueeze(-1)
        return conserva, apunta, c, x, F.silu(puerta)


class BloqueMamba(nn.Module):
    """Dos lecturas (ida y vuelta), juntas en una, y el atajo de siempre: salida = entrada + lo aprendido."""

    def __init__(self, dimension, estado, nucleo, ahorrar_memoria=False):
        super().__init__()
        self.norma = nn.LayerNorm(dimension)
        self.ida, self.vuelta = Lectura(dimension, estado, nucleo), Lectura(dimension, estado, nucleo)
        self.salida = nn.Linear(2 * dimension, dimension)
        self.ahorrar_memoria = ahorrar_memoria

    def _aprende(self, x):
        x = self.norma(x)
        partes = [self.ida(x), self.vuelta(x.flip(1))]
        a, b = (torch.cat([p[i] for p in partes]).transpose(0, 1) for i in (0, 1))              # las dos lecturas a la vez: la mitad de pasos
        h = Recorrido.apply(a.contiguous(), b.contiguous())
        c = torch.cat([p[2] for p in partes]).transpose(0, 1)
        y = torch.einsum('tbdn,tbn->tbd', h, c).transpose(0, 1).chunk(2)
        ida, vuelta = ((y[i] + partes[i][3] * m.atajo) * partes[i][4] for i, m in enumerate((self.ida, self.vuelta)))
        return self.salida(torch.cat([ida, vuelta.flip(1)], dim=-1))

    def forward(self, x):
        if self.ahorrar_memoria and self.training:
            return x + checkpoint(self._aprende, x, use_reentrant=False)       # recalcula en vez de guardar: más lento, cabe en 12 GB
        return x + self._aprende(x)
