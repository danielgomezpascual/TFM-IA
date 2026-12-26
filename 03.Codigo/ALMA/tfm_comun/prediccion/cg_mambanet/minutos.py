"""
Qué minutos hacen falta, y leer su señal de los EDF.

Motivo para cambiar: que cambie qué minutos se usan o cómo se guarda la señal.

Esta red no mira ritmos ya calculados, como la GRU: mira la ONDA. Por eso no sirve lo guardado en F03.21.CHB y hay que volver a los EDF.
Guardar toda la calma ocuparía más de 25 GB; aquí se guarda la que se examina y una muestra para estudiar.
"""

import hashlib

import numpy as np
import pandas as pd

from tfm_comun.dataset.canales import CANALES_BIPOLARES_COMUNES
from tfm_comun.prediccion.cg_mambanet import parametros as P
from tfm_comun.pruebas_entrada.almacen import cortar_clips
from tfm_comun.pruebas_entrada.bloques import bloques_lectura
from tfm_comun.pruebas_entrada.filtros import filtrar_banda
from tfm_comun.pruebas_entrada.lectura import FS, leer_trozo
from tfm_comun.senal.remuestreo import remuestrear

MINUTO_S = P.VENTANA_S * P.VENTANAS_POR_MINUTO
MUESTRAS = MINUTO_S * P.FS_HZ


def minutos_guardados(ruta_csv):
    """Los minutos que ya se eligieron en F03.21.CHB (los ⏳ y toda la calma a 1 h o más), sin los planos."""
    m = pd.read_csv(ruta_csv)
    m = m[~m.plano].drop(columns=['fila', 'plano']).reset_index(drop=True)
    return m.assign(desde_s=m.t_inicio_s + m.clip_desde_s - m.t_s)            # no se guardó, pero sale de las otras tres


def reparto_ligero(reparto, semilla=P.SEMILLA_MINUTOS):
    """El mismo examen, estudiando todos los ⏳ y una muestra de la calma (CALMA_ESTUDIO_VECES minutos por minuto ⏳)."""
    orden = pd.Series(np.random.default_rng(semilla).permutation(reparto.id_clip.nunique()), index=np.sort(reparto.id_clip.unique()))
    calma = reparto[reparto.entrenar & (reparto.clase == 'interictal')].assign(orden=lambda d: d.id_clip.map(orden)).sort_values('orden')
    cuantos = P.CALMA_ESTUDIO_VECES * reparto[reparto.entrenar & (reparto.clase == 'preictal')].groupby(['patient', 'ronda']).size()
    puesto = calma.groupby(['patient', 'ronda']).cumcount()
    tope = pd.MultiIndex.from_frame(calma[['patient', 'ronda']]).map(cuantos)
    elegida = calma[puesto.to_numpy() < np.asarray(tope, float)].drop(columns='orden')      # el orden es el mismo en todas las crisis: se repiten minutos
    return pd.concat([reparto[~(reparto.entrenar & (reparto.clase == 'interictal'))], elegida], ignore_index=True)


def minutos_necesarios(minutos, reparto, semilla=P.SEMILLA_MINUTOS):
    """Los minutos que hay que leer: todos los ⏳, los del reparto y algo de calma de los niños que no entran en el examen."""
    calma = minutos[minutos.clase == 'interictal']
    fuera = calma[~calma.patient.isin(reparto.patient.unique())]
    extra = [g.sample(min(len(g), P.CALMA_SIN_EXAMEN_MIN), random_state=semilla).id_clip for _, g in fuera.groupby('patient')]
    ids = pd.concat([minutos.id_clip[minutos.clase == 'preictal'], reparto.id_clip, *extra]).unique()
    return minutos[minutos.id_clip.isin(ids)].reset_index(drop=True)


def leer_senal(filas, ruta_edf_de, agujas_hz=(), progreso=None):
    """float16 (minutos, 16 canales, 12.000 muestras) en µV, a 200 Hz y de 0,5 a 40 Hz. Con el filtro de siempre, que no mira al futuro."""
    filas = filas.reset_index(drop=True)
    senal = np.zeros((len(filas), P.CANALES, MUESTRAS), np.float16)
    bloques = list(bloques_lectura(filas, MINUTO_S).itertuples(index=False))
    for b in (bloques if progreso is None else progreso(bloques, desc='trozos de EDF', leave=False)):
        g = filas.loc[b.posiciones]
        cruda, validos, leido = leer_trozo('chbmit', ruta_edf_de[b.file], b.desde_s, b.hasta_s)
        limpia = remuestrear(filtrar_banda(cruda, FS, 'estrecha', validos, agujas_hz)[:len(CANALES_BIPOLARES_COMUNES)], FS, P.FS_HZ)
        senal[b.posiciones] = cortar_clips(limpia, leido, g.inicio_edf_s.to_numpy(float), g.segundos_validos.to_numpy(float), MINUTO_S, P.FS_HZ)[0].clip(-6e4, 6e4)
    return senal


def senal_de_un_nino(filas, carpeta, ruta_edf_de, agujas_hz=(), progreso=None):
    """La ruta del .npy de un niño: lee sus minutos la primera vez y los guarda."""
    carpeta.mkdir(parents=True, exist_ok=True)
    texto = str(sorted(agujas_hz)) + '|'.join(filas.id_clip) + f'{P.FS_HZ}'
    ruta = carpeta / f'{filas.patient.iloc[0]}_{hashlib.md5(texto.encode()).hexdigest()[:10]}.npy'
    if not ruta.exists():
        temporal = ruta.with_suffix('.tmp')
        with open(temporal, 'wb') as f:
            np.save(f, leer_senal(filas, ruta_edf_de, agujas_hz, progreso))
        temporal.replace(ruta)                                                 # nunca queda a medias
    return ruta
