"""
Leer del EDF los minutos que hacen falta y guardarlos por niño: la entrada de la red y su pico en µV.

Motivo para cambiar: que cambie cómo se lee un minuto o cómo se guarda.

Se leen TODOS de nuevo, los ⏳ y la calma vieja también. Si unos vinieran de F02.05 y otros de aquí, una diferencia mínima al leer podría decirle a
la red cuál es cuál. La limpieza es la de siempre (F02.02 + F02.05): 16 canales, 0,5-40 Hz, y la potencia de cada segundo de 1 a 40 Hz.
"""

import hashlib

import numpy as np
import pandas as pd

from tfm_comun.adaptador.log_fft import log_fft_clips, picos_uv
from tfm_comun.dataset.canales import CANALES_BIPOLARES_COMUNES
from tfm_comun.prediccion.una_hora import parametros as P
from tfm_comun.pruebas_entrada.almacen import cortar_clips
from tfm_comun.pruebas_entrada.bloques import bloques_lectura
from tfm_comun.pruebas_entrada.filtros import filtrar_banda
from tfm_comun.pruebas_entrada.lectura import FS, leer_trozo

N_CANALES = len(CANALES_BIPOLARES_COMUNES)


def huella(filas, agujas_hz):
    """Un código que cambia si cambian los minutos o las agujas: lo guardado con otra huella no se usa."""
    texto = str(sorted(agujas_hz)) + '|'.join(filas.id_clip) + str(np.round(filas.inicio_edf_s.to_numpy(float), 3).sum())
    return hashlib.md5(texto.encode()).hexdigest()[:10]


def leer_minutos(filas, ruta_edf_de, agujas_hz=(), progreso=None):
    """(lfft, picos): float16 (minutos, 60, 16, 40) y el pico en µV de cada uno, en el orden de filas."""
    filas = filas.reset_index(drop=True)
    lfft, picos = np.full((len(filas), P.MINUTO_S, N_CANALES, 40), np.nan, np.float16), np.zeros(len(filas), np.float32)
    bloques = list(bloques_lectura(filas, P.MINUTO_S).itertuples(index=False))
    for b in (bloques if progreso is None else progreso(bloques, desc='trozos de EDF', leave=False)):
        g = filas.loc[b.posiciones]
        senal, validos, leido = leer_trozo('chbmit', ruta_edf_de[b.file], b.desde_s, b.hasta_s)
        limpia = filtrar_banda(senal, FS, 'estrecha', validos, agujas_hz)[:N_CANALES]
        trozos, reales = cortar_clips(limpia, leido, g.inicio_edf_s.to_numpy(float), g.segundos_validos.to_numpy(float), P.MINUTO_S)
        lfft[b.posiciones], picos[b.posiciones] = log_fft_clips(trozos, FS, reales), picos_uv(trozos, FS, reales)
    return lfft, picos


def minutos_de_un_nino(filas, carpeta, ruta_edf_de, agujas_hz=(), progreso=None):
    """Los minutos de un niño: los lee del EDF la primera vez y los guarda. Devuelve la ruta del .npy y los picos."""
    carpeta.mkdir(parents=True, exist_ok=True)
    nombre = f'{filas.patient.iloc[0]}_{huella(filas, agujas_hz)}'
    ruta, ruta_picos = carpeta / f'{nombre}.npy', carpeta / f'{nombre}_picos.csv'
    if not (ruta.exists() and ruta_picos.exists()):
        lfft, picos = leer_minutos(filas, ruta_edf_de, agujas_hz, progreso)
        temporal = carpeta / f'{nombre}.tmp'
        with open(temporal, 'wb') as f:
            np.save(f, lfft)
        temporal.replace(ruta)                                                          # nunca queda a medias
        pd.DataFrame({'id_clip': filas.id_clip.to_numpy(), 'pico_uv': picos}).to_csv(ruta_picos, index=False)
    return ruta, pd.read_csv(ruta_picos).pico_uv.to_numpy()
