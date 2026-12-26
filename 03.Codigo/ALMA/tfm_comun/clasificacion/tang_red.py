"""La red de Tang et al. (ICLR 2022) con su grafo de distancias y su preentreno, lista para nuestras crisis (F05.26.TUSZ).

Motivo para cambiar: que cambie cómo se monta la red de Tang, su grafo o cómo se cargan sus pesos.

En sencillo:
    1. GRAFO: cada electrodo es un nudo; dos electrodos se unen si están cerca en la cabeza (distancia 3D ≤ 0,9), con más
       fuerza cuanto más cerca (exp(-(d/σ)²)). Es el grafo de "distancias" de Tang, el que mejor le funcionó con 12 s.
    2. RED (tang_original.py, sin tocar): una GRU en la que cada operación mira también a los vecinos del grafo (DCGRU),
       2 capas de 64 unidades. Lee los 12 segundos uno a uno y, al final, cada electrodo da su opinión; se queda la más alta.
    3. PREENTRENO: Tang enseñó a la red (3 capas) a adivinar los 12 s siguientes de EEG, sin etiquetas. Para clasificar copia
       las 2 primeras capas y deja la última capa de la red (la que da el tipo) al azar. Aquí se hace igual (build_finetune_model).

Los pesos se leen con weights_only=True: solo números, nunca código.
"""

import hashlib
import types

import numpy as np
import pandas as pd
import torch

from tfm_comun.clasificacion import tang_original as TO
from tfm_comun.red.reproducibilidad import fijar_semillas

# Los 19 electrodos de Tang, en su orden (constants.py: INCLUDED_CHANNELS, sin 'EEG ')
ELECTRODOS = ('FP1', 'FP2', 'F3', 'F4', 'C3', 'C4', 'P3', 'P4', 'O1', 'O2', 'F7', 'F8', 'T3', 'T4', 'T5', 'T6', 'FZ', 'CZ', 'PZ')
# Los pares que Tang cambia al reflejar (data_utils.get_swap_pairs). Su código no cambia P3 <-> P4: se deja igual que él.
PARES_ESPEJO = (('FP1', 'FP2'), ('F3', 'F4'), ('F7', 'F8'), ('C3', 'C4'), ('T3', 'T4'), ('T5', 'T6'), ('O1', 'O2'))
FS_TANG, PASOS, FRECUENCIAS = 200, 12, 100       # 200 Hz, 12 pasos de 1 s, 100 números (0-99 Hz) por electrodo
UMBRAL_DISTANCIA = 0.9                           # generate_adj_mx.ipynb: thresh = 0.9
# Su normalización: una media y una desviación para todo (data/file_markers_classification/*_fft_12s_single.pkl, leídas sin
# ejecutar el fichero). Son de la log-FFT en µV de su train v1.5.2: si la nuestra se parece, estamos en las mismas unidades.
MEDIA_TANG, DESVIACION_TANG = 3.981457343719602, 1.5870710479224472
# Sus ajustes de la red (args.py y README, clasificación): 2 capas DCGRU de 64, difusión 2, tanh, laplaciano, dropout 0,5
ARQUITECTURA = {'num_nodes': len(ELECTRODOS), 'num_rnn_layers': 2, 'rnn_units': 64, 'input_dim': FRECUENCIAS, 'max_diffusion_step': 2,
                'dcgru_activation': 'tanh', 'filter_type': 'laplacian', 'dropout': 0.5}
CAPAS_PREENTRENO = 3                             # args.pretrained_num_rnn_layers


def matriz_distancias(ruta_csv):
    """El grafo de distancias de Tang (generate_adj_mx.ipynb, get_adjacency_matrix), desde su distances_3d.csv."""
    tabla = pd.read_csv(ruta_csv)
    tabla['de'], tabla['a'] = tabla['from'].str.replace('EEG ', ''), tabla['to'].str.replace('EEG ', '')
    posicion = {e: i for i, e in enumerate(ELECTRODOS)}
    d = np.full((len(ELECTRODOS), len(ELECTRODOS)), np.inf, np.float32)
    for f in tabla.itertuples():
        if f.de in posicion and f.a in posicion:
            d[posicion[f.de], posicion[f.a]] = f.distance
    sigma = d[~np.isinf(d)].flatten().std()
    adyacencia = np.exp(-np.square(d / sigma))
    adyacencia[d > UMBRAL_DISTANCIA] = 0
    return adyacencia


def orden_espejo():
    """Para cada electrodo, cuál ocupa su sitio al reflejar izquierda <-> derecha (FP1 <-> FP2...); los del centro se quedan."""
    origen = list(range(len(ELECTRODOS)))
    for a, b in PARES_ESPEJO:
        i, j = ELECTRODOS.index(a), ELECTRODOS.index(b)
        origen[i], origen[j] = j, i
    return np.array(origen)


ORIGEN_ESPEJO = orden_espejo()


def soporte(adyacencia):
    """El 'support' de la red: el laplaciano escalado, con lambda_max calculado (dataloader_classification._compute_supports)."""
    return torch.FloatTensor(TO.calculate_scaled_laplacian(adyacencia, lambda_max=None).toarray())


def soportes(adyacencia):
    """(normal, reflejado): al reflejar los electrodos, Tang refleja también el grafo (_get_combined_graph con swap_nodes)."""
    o = ORIGEN_ESPEJO
    return soporte(adyacencia), soporte(adyacencia[np.ix_(o, o)])


class RedTang(torch.nn.Module):
    """(lote, 12, 19, 100), pasos con señal (lote,), soporte (lote, 19, 19) -> (lote, clases)."""

    def __init__(self, n_clases, dispositivo):
        super().__init__()
        # Como en train.py de Tang: la red necesita saber el dispositivo (crea en él el estado inicial de la GRU)
        self.red = TO.DCRNNModel_classification(types.SimpleNamespace(**ARQUITECTURA), n_clases, device=dispositivo)

    def forward(self, x, pasos, soporte_lote):
        return self.red(x, pasos, [soporte_lote])


def huella_fichero(ruta):
    """SHA-256 de un fichero: para apuntar qué pesos se usaron."""
    h = hashlib.sha256()
    with open(ruta, 'rb') as f:
        for trozo in iter(lambda: f.read(1 << 20), b''):
            h.update(trozo)
    return h.hexdigest()


def leer_preentreno(ruta):
    """Las 2 primeras capas del codificador preentrenado de Tang (solo números). Su fichero guarda {'model_state': ...}."""
    estado = torch.load(ruta, map_location='cpu', weights_only=True)['model_state']
    nombres = [f'encoder.encoding_cells.{c}.{p}.{w}' for c in range(ARQUITECTURA['num_rnn_layers'])
               for p in ('dconv_gate', 'dconv_candidate') for w in ('weight', 'biases')]
    faltan = [n for n in nombres if n not in estado]
    assert not faltan, f'El fichero no es el preentreno de Tang que esperamos: faltan {faltan[:3]}'
    assert any(k.startswith(f'encoder.encoding_cells.{CAPAS_PREENTRENO - 1}.') for k in estado), 'Se esperaba un preentreno de 3 capas.'
    return {n: estado[n].float() for n in nombres}


def crear(semilla, dispositivo, n_clases, preentreno=None):
    """La red con su capa final al azar (fijada por la semilla). preentreno: lo de leer_preentreno(), o None para el control."""
    fijar_semillas(semilla)
    red = RedTang(n_clases, torch.device(dispositivo))
    if preentreno is not None:
        propio = red.red.state_dict()
        for n, v in preentreno.items():
            assert propio[n].shape == v.shape, f'{n}: la red espera {tuple(propio[n].shape)} y el preentreno trae {tuple(v.shape)}'
        faltan, sobran = red.red.load_state_dict(preentreno, strict=False)
        assert not sobran, f'Sobran pesos: {sobran[:3]}'
        assert set(faltan) == {'fc.weight', 'fc.bias'}, f'Solo debería quedar al azar la capa final; quedan {faltan[:5]}'
    return red.to(dispositivo)
