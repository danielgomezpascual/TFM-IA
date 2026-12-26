"""NeuroGNN (Hajisafi et al., PAKDD 2024) para nuestros clips: la red (F05.22.TUSZ).

Motivo para cambiar: que cambie la arquitectura de NeuroGNN o cómo se adapta a nuestros canales.

Adaptado de https://github.com/USC-InfoLab/NeuroGNN (commit 3e0b48d), licencia MIT, Copyright (c) 2024 Arash Hajisafi:
    Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation
    files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy,
    modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software
    is furnished to do so, subject to the following conditions: the above copyright notice and this permission notice shall be
    included in all copies or substantial portions of the Software. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY
    KIND, EXPRESS OR IMPLIED. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY.

En sencillo:
    1. A los 16 canales se les añaden ZONAS: cada una es la media de los canales de esa parte de la cabeza.
    2. Cada canal y cada zona se lee segundo a segundo, hacia delante y hacia atrás (GRU de dos sentidos).
    3. Se decide quién está conectado con quién juntando tres cosas: lo cerca que están, lo que se parecen sus zonas y cuánto
       se parece su señal (atención). Las conexiones débiles se quitan.
    4. Cada canal mezcla su información con la de sus vecinos, tres veces (GCN), y al final se resume por zonas.

Igual que el original: capas, tamaños (512 y 256), atención de 8 cabezas, corte de conexiones, resumen por zonas y pesos iniciales.
Lo que cambia, y por qué:
    - 16 canales bipolares en vez de 19 electrodos, y 4 zonas en vez de 6. La distancia es la que hay entre los puntos medios.
    - Entran 40 frecuencias por segundo (las nuestras) en vez de 100.
    - El original describe cada zona con un modelo de lenguaje. Aquí, con su sitio: zonas que toca y lado.
    - El original calcula las conexiones con la media del LOTE también al examinar, así que la nota de una crisis depende de
      con qué otras se examine. Aquí se guarda la media del aprendizaje y se usa esa, como hace BatchNorm.
"""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from tfm_comun.dataset.canales import CANALES_BIPOLARES_COMUNES as CANALES, REGION_ELECTRODO, REGIONES
from tfm_comun.red.reproducibilidad import fijar_semillas

ZONAS = {'delante': ('FP1-F7', 'FP1-F3', 'FP2-F8', 'FP2-F4'), 'centro': ('F3-C3', 'C3-P3', 'F4-C4', 'C4-P4'),
         'temporal': ('F7-T3', 'T3-T5', 'F8-T4', 'T4-T6'), 'detrás': ('T5-O1', 'P3-O1', 'T6-O2', 'P4-O2')}
DE_ZONA = [[CANALES.index(c) for c in canales] for canales in ZONAS.values()]
# Dónde está cada electrodo (cabeza = esfera de radio 1): salen de las distancias que publican Tang et al. y NeuroGNN
SITIO = {'FP1': (0.213, -0.951, -0.309), 'FP2': (0.213, -0.951, 0.309), 'F7': (0.213, -0.588, -0.809), 'F8': (0.213, -0.588, 0.809),
         'T3': (0.213, 0, -1), 'T4': (0.213, 0, 1), 'T5': (0.213, 0.588, -0.809), 'T6': (0.213, 0.588, 0.809), 'O1': (0.213, 0.951, -0.309), 'O2': (0.213, 0.951, 0.309),
         'F3': (-0.285, -0.672, -0.549), 'F4': (-0.285, -0.672, 0.549), 'C3': (-0.494, 0, -0.707), 'C4': (-0.494, 0, 0.707), 'P3': (-0.285, 0.672, -0.549), 'P4': (-0.285, 0.672, 0.549)}
DISTANCIA_MAX, POTENCIA, CORTE = 0.9, 2.5, 0.08                     # los del código original


def conexiones_por_distancia():
    """(20, 20): 1 = mismo sitio, 0 = más lejos de DISTANCIA_MAX. Una zona está a la distancia media de sus canales."""
    p = np.array([np.mean([SITIO[e] for e in c.split('-')], axis=0) for c in CANALES])
    d = np.linalg.norm(p[:, None] - p[None], axis=2)
    n, m = len(CANALES), len(ZONAS)
    t = np.zeros((n + m, n + m))
    t[:n, :n] = d
    for i, a in enumerate(DE_ZONA):
        t[:n, n + i] = t[n + i, :n] = d[:, a].mean(1)
        for j, b in enumerate(DE_ZONA):
            if i != j:
                t[n + i, n + j] = d[np.ix_(a, b)].mean()
    return np.where(t > DISTANCIA_MAX, 0, np.exp(-np.square(t / t.std()))).astype(np.float32)


def descripciones():
    """(20, zonas + lados): qué parte de la cabeza toca cada canal y de qué lado es. Una zona es la media de sus canales."""
    filas = []
    for c in CANALES:
        e = c.split('-')
        filas.append([sum(REGION_ELECTRODO[x] == r for x in e) / 2 for r in REGIONES] + [float(int(e[0][-1]) % 2 == 1), float(int(e[0][-1]) % 2 == 0)])
    filas = np.array(filas, np.float32)
    return np.concatenate([filas, [filas[i].mean(0) for i in DE_ZONA]]).astype(np.float32)


class NeuroGNN(nn.Module):
    """(lote, pasos, 16, frecuencias) -> (lote, clases). La máscara no se usa: el original tampoco quita el relleno."""

    def __init__(self, n_clases=3, n_frecuencias=40, ancho=512, ancho_grafo=256, capas_grafo=3, cabezas=8, dropout=0.2, dropout_final=0.5,
                 volumen=0.2, desviacion=None):
        super().__init__()
        self.volumen = volumen                                       # al aprender, la señal se multiplica por 0,8-1,2 al azar
        nodos = len(CANALES) + len(ZONAS)
        self.entrada = nn.Sequential(nn.Linear(n_frecuencias, 256), nn.ReLU(), nn.Linear(256, 512), nn.ReLU(), nn.Dropout(dropout))
        self.norma_entrada = nn.LayerNorm(512)
        self.gru = nn.GRU(512, ancho, batch_first=True, bidirectional=True)
        self.norma_gru = nn.LayerNorm(2 * ancho)
        self.atencion = nn.MultiheadAttention(2 * ancho, cabezas, dropout, batch_first=True)
        self.resumen, self.norma_resumen = nn.Linear(2 * ancho, ancho), nn.LayerNorm(ancho)
        self.sitio, self.norma_sitio = nn.Linear(len(REGIONES) + 2, ancho), nn.LayerNorm(ancho)
        self.reparto = nn.Parameter(torch.tensor(0.5))               # cuánto pesa la distancia frente al parecido de las zonas
        self.grafo = nn.ModuleList([nn.Linear(2 * ancho if i == 0 else ancho_grafo, ancho_grafo) for i in range(capas_grafo)])
        self.normas_grafo = nn.ModuleList([nn.LayerNorm(ancho_grafo) for _ in range(capas_grafo - 1)])
        self.atajo, self.norma_final = nn.Linear(2 * ancho, ancho_grafo), nn.LayerNorm(ancho_grafo)
        self.final = nn.Sequential(nn.Dropout(dropout_final), nn.ReLU(), nn.Linear(ancho_grafo, n_clases))
        self.register_buffer('distancia', torch.as_tensor(conexiones_por_distancia()))
        self.register_buffer('descripcion', torch.as_tensor(descripciones()))
        self.register_buffer('atencion_media', torch.full((nodos, nodos), 1 / nodos))
        self.register_buffer('escala', torch.ones(len(CANALES), n_frecuencias) if desviacion is None else torch.as_tensor(desviacion, dtype=torch.float32).reshape(-1, len(CANALES), n_frecuencias)[0].clone())
        for nombre, p in self.named_parameters():
            if nombre.startswith('final') or 'norma' in nombre or nombre == 'reparto':
                continue
            if 'bias' in nombre:
                nn.init.zeros_(p)
            elif nombre.startswith('gru'):
                nn.init.xavier_normal_(p)
            else:
                nn.init.xavier_uniform_(p)

    def conexiones(self, h):
        """(20, 20): quién está conectado con quién. Al aprender sale del lote; al examinar, de la media guardada."""
        if self.training:
            atencion = self.atencion(h, h, h)[1].mean(0)
            with torch.no_grad():
                self.atencion_media.lerp_(atencion.detach(), 0.1)
        else:
            atencion = self.atencion_media
        s = F.normalize(self.norma_sitio(self.sitio(self.descripcion)), dim=-1)
        a = (self.reparto * self.distancia + (1 - self.reparto) * (s @ s.T).abs()) * atencion
        with torch.no_grad():
            quedan = (a / a.max(1, keepdim=True).values).clamp(min=0) ** POTENCIA > CORTE
        return a * quedan

    def forward(self, x, mascara=None):
        if self.training and self.volumen:
            factor = 1 + self.volumen * (2 * torch.rand(len(x), 1, 1, 1, device=x.device) - 1)
            x = x + torch.log10(factor) / self.escala
        x = torch.cat([x] + [x[:, :, i].mean(2, keepdim=True) for i in DE_ZONA], dim=2)
        lote, pasos, nodos, f = x.shape
        z = self.norma_entrada(self.entrada(x.transpose(1, 2).reshape(lote * nodos, pasos, f)))
        h = self.norma_gru(self.gru(z)[1].transpose(0, 1).reshape(lote, nodos, -1))
        a = self.conexiones(h)
        nodo = torch.cat([self.norma_resumen(F.relu(self.resumen(h))), self.norma_sitio(self.sitio(self.descripcion)).expand(lote, -1, -1)], dim=2)
        g = F.relu(a.T @ self._sin_bias(0, nodo) + self.grafo[0].bias)
        for i in range(1, len(self.grafo)):
            g = F.relu(self.normas_grafo[i - 1](a.T @ self._sin_bias(i, g) + self.grafo[i].bias + g))
        g = self.norma_final(g + F.relu(self.atajo(nodo)))
        zonas = [g[:, i].max(1).values for i in DE_ZONA] + [g[:, len(CANALES):].max(1).values]
        return self.final(torch.stack(zonas, 1).mean(1))

    def _sin_bias(self, i, x):
        return x @ self.grafo[i].weight.T


def crear(arquitectura, semilla, dispositivo, desviacion=None):
    fijar_semillas(semilla)
    return NeuroGNN(**arquitectura, desviacion=desviacion).to(dispositivo)
