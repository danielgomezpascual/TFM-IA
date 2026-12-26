"""CBraMod adaptada a nuestra clasificación: la red de sus autores + una cabeza para nuestros 3 grupos (F05.25.TUSZ).

Motivo para cambiar: que cambie cómo se pone la cabeza a CBraMod o cómo se cargan sus pesos.

En sencillo:
    1. Cada canal se parte en trozos de 1 s (200 muestras): 16 canales × 12 trozos.
    2. CBraMod (12 capas) mira cada trozo junto a los demás trozos del MISMO canal (tiempo) y a los demás canales del MISMO
       segundo (espacio), por separado: por eso se llama "criss-cross" (en cruz). Devuelve 200 números por trozo.
    3. CABEZA (nuestra): la media de los 12 segundos de cada canal (16 × 200), y dos capas que dan focal, generalizada o ausencia.
       Se hace la media en el tiempo porque la crisis puede empezar en cualquier segundo del clip (clips desplazados), y se
       guarda cada canal por separado porque DÓNDE ocurre es lo que separa una focal de una generalizada.
Los autores, con TUEV (también 16 canales bipolares y en el mismo orden que los nuestros), aplanan todos los trozos. Con
12 trozos eso serían 38.400 números de entrada y 92 millones de pesos solo en la cabeza: con 2.000 crisis aprendería de memoria.

Los pesos preentrenados se leen con weights_only=True: solo números, nunca código.
"""

import hashlib

import torch
from torch import nn

from tfm_comun.clasificacion.cbramod_original import CBraMod
from tfm_comun.red.reproducibilidad import fijar_semillas

CANALES, PASOS, MUESTRAS = 16, 12, 200        # 16 canales × 12 s × 200 Hz
ESCALA_UV = 100                               # los autores dan la señal en µV divididos entre 100


class CBraModClasificacion(nn.Module):
    """(lote, 16, 12, 200) -> (lote, clases)."""

    def __init__(self, n_clases=3, dropout=0.1):
        super().__init__()
        self.backbone = CBraMod(in_dim=200, out_dim=200, d_model=200, dim_feedforward=800, seq_len=30, n_layer=12, nhead=8)
        self.backbone.proj_out = nn.Identity()
        self.cabeza = nn.Sequential(nn.Flatten(), nn.Linear(CANALES * 200, 200), nn.ELU(), nn.Dropout(dropout), nn.Linear(200, n_clases))

    def forward(self, x):
        return self.cabeza(self.backbone(x).mean(dim=2))          # media de los 12 segundos de cada canal


def huella_fichero(ruta):
    """SHA-256 de un fichero: para apuntar qué pesos se usaron."""
    h = hashlib.sha256()
    with open(ruta, 'rb') as f:
        for trozo in iter(lambda: f.read(1 << 20), b''):
            h.update(trozo)
    return h.hexdigest()


def leer_preentreno(ruta):
    """El estado de CBraMod que publican los autores (solo números)."""
    return torch.load(ruta, map_location='cpu', weights_only=True)


def crear(semilla, dispositivo, preentreno=None, n_clases=3):
    """La red con la cabeza al azar (fijada por la semilla). preentreno: el estado de leer_preentreno(), o None para el control."""
    fijar_semillas(semilla)
    red = CBraModClasificacion(n_clases)
    if preentreno is not None:
        estado = {k: v for k, v in preentreno.items() if not k.startswith('proj_out.')}
        faltan, sobran = red.backbone.load_state_dict(estado, strict=False)
        assert not sobran and not faltan, f'Los pesos no encajan con la red: faltan {faltan[:3]}, sobran {sobran[:3]}'
    return red.to(dispositivo)
