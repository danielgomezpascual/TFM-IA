"""La red SeizureTransformer, para poder usar sus pesos ya entrenados.

Motivo para cambiar: que cambie la red externa. Los nombres de las capas son los de su model.pth: no se pueden tocar.

En sencillo: baja (resume 60 s de EEG en 480 pasos), mira todos los pasos a la vez (el "transformer") y vuelve a subir
hasta dar una nota por muestra. Tiene forma de U.

Código basado en el original de Wu, Zhao y Yener (github.com/keruiwu/SeizureTransformer, licencia MIT) y en la versión
de braindecode (licencia MIT de ese modelo). Aquí solo se usa para poner nota, nunca para entrenar.
"""

import hashlib

import torch
import torch.nn as nn
import torch.nn.functional as F

from tfm_comun.deteccion.externa.parametros import HUELLA_PESOS, RUTA_PESOS

FILTROS = (32, 64, 128, 256, 512)


def _misma_longitud(x, k):
    """Ceros a los lados para que la convolución no acorte la señal (si k es par, el que sobra va a la derecha)."""
    return F.pad(x, ((k - 1) // 2, k // 2))


class _Convoluciones(nn.Module):
    def __init__(self, entradas, salidas, tamanos):
        super().__init__()
        self.convs = nn.ModuleList(nn.Conv1d(a, b, k) for a, b, k in zip(entradas, salidas, tamanos))

    def capa(self, i, x):
        return F.elu(self.convs[i](_misma_longitud(x, self.convs[i].kernel_size[0])))


class _Residual(nn.Module):
    def __init__(self, k):
        super().__init__()
        self.k = k
        self.norm1, self.conv1 = nn.BatchNorm1d(512, eps=1e-3), nn.Conv1d(512, 512, k)
        self.norm2, self.conv2 = nn.BatchNorm1d(512, eps=1e-3), nn.Conv1d(512, 512, k)

    def forward(self, x):
        y = self.conv1(_misma_longitud(F.relu(self.norm1(x)), self.k))
        return x + self.conv2(_misma_longitud(F.relu(self.norm2(y)), self.k))


class _Residuales(nn.Module):
    def __init__(self):
        super().__init__()
        self.members = nn.ModuleList(_Residual(k) for k in (3, 3, 3, 3, 2, 3, 2))


class _Posicion(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('pe', torch.zeros(6000, 1, 512))          # los valores vienen con los pesos


class SeizureTransformer(nn.Module):
    """Entra (ventanas, 19 electrodos, 15.360 muestras); sale una nota por muestra (logit: sin pasar aún a 0-1)."""

    def __init__(self):
        super().__init__()
        self.encoder = _Convoluciones((19, *FILTROS[:-1]), FILTROS, (11, 9, 7, 7, 5))
        self.res_cnn_stack = _Residuales()
        self.position_encoding = _Posicion()
        self.transformer_encoder = nn.TransformerEncoder(nn.TransformerEncoderLayer(512, 4, 2048, 0.1, batch_first=True), 8,
                                                         enable_nested_tensor=False)
        self.decoder_d = _Convoluciones((512, *FILTROS[:0:-1]), FILTROS[::-1], (3, 5, 5, 7, 7))
        self.conv_d = nn.Conv1d(32, 1, 11)

    def forward(self, x):
        niveles = []
        for i in range(5):                                             # 1) bajar
            x = self.encoder.capa(i, x)
            niveles.append(x)
            x = F.max_pool1d(x, 2)
        for bloque in self.res_cnn_stack.members:
            x = bloque(x)
        pasos = x.transpose(1, 2)                                      # 2) mirar los 60 s a la vez
        pasos = pasos + self.position_encoding.pe[:pasos.shape[1], 0]
        x = x + self.transformer_encoder(pasos).transpose(1, 2)
        for i in range(5):                                             # 3) subir
            x = self.decoder_d.capa(i, F.interpolate(x, scale_factor=2.0, mode='nearest')) + niveles[4 - i]
        return self.conv_d(_misma_longitud(x, 11))[:, 0]


def huella_fichero(ruta=RUTA_PESOS):
    """El SHA-256 del fichero: su huella dactilar."""
    with open(ruta, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def cargar_red(dispositivo, ruta=RUTA_PESOS):
    """La red con sus pesos, lista para poner nota. Antes de abrir el fichero, comprueba su huella."""
    assert huella_fichero(ruta) == HUELLA_PESOS, f'{ruta} no es el fichero original: no lo uses.'
    pesos = torch.load(ruta, map_location='cpu', weights_only=True)    # weights_only: no puede ejecutar código
    red = SeizureTransformer()
    # El fichero trae una capa suelta que la red original no usa ('transformer_encoder_layer.'): se deja fuera
    red.load_state_dict({k: v for k, v in pesos.items() if not k.startswith('transformer_encoder_layer.')}, strict=True)
    return red.to(dispositivo).eval().requires_grad_(False)
