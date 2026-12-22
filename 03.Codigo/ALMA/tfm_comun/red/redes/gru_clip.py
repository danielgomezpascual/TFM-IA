"""
Red GRU que lee un clip de F02.05 segundo a segundo (F03.04.CHB): la primera red de 🧒 CHB-MIT.

Motivo para cambiar: que cambie la arquitectura de esta red.

Imagen: fase_03_prediccion/chbmit/img/gru_lee_el_clip.png

En sencillo, como quien escucha una canción y se va acordando de lo que ha sonado:
    1. Cada segundo del clip son 16 canales × 40 frecuencias = 640 números. Una capa los resume en `resumen_paso`
       (64) números: "cómo suena el cerebro en este segundo". La misma capa para todos los segundos.
    2. La GRU lee esos resúmenes en orden, del segundo 1 al 60, y va guardando una MEMORIA de lo que ha visto.
       En cada segundo decide qué recuerda y qué olvida. Así nota si algo va cambiando a lo largo del minuto,
       que es justo lo que XGBoost no ve (él resume el minuto en medias y no sabe el orden).
    3. Con la memoria del ÚLTIMO segundo con señal, una capa final da un número (logit). La nota de 0 a 1 es
       sigmoide(logit): cuanto más alta, más "se acerca una crisis".

Entrada: x (lote, pasos, 16, 40) ya normalizada (red/clips/en_memoria.py) y la máscara (lote, pasos), True en los
segundos con señal real. Los segundos de relleno van al final del clip: la red los lee, pero la nota sale de la
memoria del último segundo real, así que no cuentan.

Es la misma idea que la red GRU por segundos de Tang et al. (2022) sin el grafo (gru_segundos.py), adaptada al
formato de clip de F02.05 (pasos × canales × frecuencias) y con la máscara de relleno.
"""

import torch
from torch import nn

ARQUITECTURA_GRU_CLIP = {'tipo': 'gru_clip', 'resumen_paso': 64, 'memoria_gru': 64, 'capas_gru': 2, 'dropout': 0.3}


class RedGRUClip(nn.Module):
    """GRU sobre los segundos de un clip. Parámetros: los de ARQUITECTURA_GRU_CLIP (sin 'tipo')."""

    def __init__(self, n_canales=16, n_frecuencias=40, resumen_paso=64, memoria_gru=64, capas_gru=2, dropout=0.3):
        super().__init__()
        self.proyeccion = nn.Sequential(nn.Linear(n_canales * n_frecuencias, resumen_paso), nn.LayerNorm(resumen_paso),
                                        nn.GELU(), nn.Dropout(dropout))
        self.gru = nn.GRU(resumen_paso, memoria_gru, num_layers=capas_gru, batch_first=True,
                          dropout=dropout if capas_gru > 1 else 0.0)
        self.final = nn.Sequential(nn.Dropout(dropout), nn.Linear(memoria_gru, 1))

    def forward(self, x, mascara=None):
        lote, pasos = x.shape[:2]
        # 1) Resumen de cada segundo: (lote, pasos, 640) -> (lote, pasos, resumen_paso)
        resumen = self.proyeccion(x.reshape(lote, pasos, -1))
        # 2) La GRU lee los segundos en orden: salida = la memoria después de cada segundo
        salida, _ = self.gru(resumen)
        # 3) La memoria del último segundo con señal (sin máscara, el último)
        if mascara is None:
            ultimo = torch.full((lote,), pasos - 1, device=x.device, dtype=torch.long)
        else:
            posiciones = torch.arange(pasos, device=x.device)[None, :].expand(lote, -1)
            ultimo = torch.where(mascara, posiciones, torch.zeros_like(posiciones)).max(dim=1).values
        memoria = salida[torch.arange(lote, device=x.device), ultimo]
        return self.final(memoria).squeeze(-1)
