"""
Medir un EDF entero de 🧒 CHB-MIT, minuto a minuto.

Motivo para cambiar: que cambie qué se mide de cada minuto.

De cada minuto (60 s seguidos desde el principio del fichero) se guarda:
    nivel   : cuánta potencia hay de cada banda en cada canal (5 × 16 = 80), la misma cuenta que la línea base
    sueno   : 3 números de todo el cerebro que cambian al dormirse:
                lento_rapido  delta menos beta (sube con el sueño profundo)
                husos         ritmo de 12-15 Hz en el centro, comparado con lo más rápido (sale en el sueño ligero)
                amplitud      tamaño de la señal (log10 de µV)
    puntas  : cuántas puntas hay en cada canal (para el siguiente notebook)
La lectura y el filtro son los de F03.00.CHB (receta A), que reproducía el adaptador.
"""

import numpy as np

from tfm_comun.dataset.chbmit.canales import CANALES_COMUNES_CHBMIT
from tfm_comun.dataset.canales import CANALES_BIPOLARES_COMUNES
from tfm_comun.prediccion.contexto_largo import parametros as P
from tfm_comun.prediccion.contexto_largo.puntas import contar_puntas
from tfm_comun.pruebas_entrada.filtros import filtrar_banda
from tfm_comun.pruebas_entrada.lectura import FS, leer_trozo
from tfm_comun.pruebas_entrada.medidas import log_fft_segundos, medidas_de_lfft

SUENO = ['lento_rapido', 'husos', 'amplitud']
N_CANALES = len(CANALES_BIPOLARES_COMUNES)
N_NIVEL = len(P.BANDAS) * N_CANALES
_CENTRO = [CANALES_COMUNES_CHBMIT.index(c) for c in P.CANALES_HUSOS]


def _entre(espectro, frecuencias, hz):
    return np.nanmean(espectro[..., (frecuencias >= hz[0]) & (frecuencias < hz[1])], axis=(1, 2, 3))


def _sueno(minutos, espectro, frecuencias, nivel):
    por_banda = nivel.reshape(len(nivel), len(P.BANDAS), N_CANALES)
    lento_rapido = np.nanmean(por_banda[:, P.BANDAS.index('delta')] - por_banda[:, P.BANDAS.index('beta')], axis=1)
    centro = espectro[:, _CENTRO]
    husos = _entre(centro, frecuencias, P.HUSOS_HZ) - _entre(centro, frecuencias, P.COMPARAR_HUSOS_HZ)
    amplitud = np.log10(np.maximum(np.median(minutos.std(axis=-1), axis=1), 1e-3))
    return np.stack([lento_rapido, husos, amplitud], axis=1).astype(np.float32)


def medir_edf(ruta_edf, duracion_s, agujas_hz=()):
    """Los minutos completos de un EDF: diccionario con 'inicio_s' (segundo del fichero), 'nivel', 'sueno' y 'puntas'."""
    partes = []
    n_minutos = int(duracion_s // P.MINUTO_S)
    for primero in range(0, n_minutos, P.TROZO_S // P.MINUTO_S):
        n = min(P.TROZO_S // P.MINUTO_S, n_minutos - primero)
        desde = primero * P.MINUTO_S
        senal, validos, leido = leer_trozo('chbmit', ruta_edf, desde, desde + n * P.MINUTO_S)
        limpia = filtrar_banda(senal, FS, 'estrecha', validos, agujas_hz)[:N_CANALES]
        a, largo = int(round((desde - leido) * FS)), P.MINUTO_S * int(FS)
        n = min(n, (limpia.shape[1] - a) // largo)
        if n <= 0:
            continue
        minutos = limpia[:, a:a + n * largo].reshape(N_CANALES, n, largo).transpose(1, 0, 2)
        espectro, frecuencias = log_fft_segundos(minutos, FS, np.full(n, float(P.MINUTO_S)))
        nivel = medidas_de_lfft(espectro, frecuencias, P.BANDAS, list(range(N_CANALES)))[:, :N_NIVEL]
        partes.append({'inicio_s': desde + P.MINUTO_S * np.arange(n, dtype=np.float64), 'nivel': nivel,
                       'sueno': _sueno(minutos, espectro, frecuencias, nivel), 'puntas': contar_puntas(minutos, FS)})
    if not partes:
        return {'inicio_s': np.empty(0), 'nivel': np.empty((0, N_NIVEL), np.float32),
                'sueno': np.empty((0, len(SUENO)), np.float32), 'puntas': np.empty((0, N_CANALES), np.int16)}
    return {k: np.concatenate([p[k] for p in partes]) for k in partes[0]}
