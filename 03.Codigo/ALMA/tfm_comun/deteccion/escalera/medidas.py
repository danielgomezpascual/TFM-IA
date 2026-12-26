"""
(XGBoost) Las medidas de la diferencia con lo normal del paciente y las de las copias debilitadas.

Motivo para cambiar: que cambie qué se mide de la diferencia con lo normal o de las copias.

En sencillo:
    - Diferencia con lo normal: a cada clip se le resta su fondo (F02.05.TUSZ) y se mide el NIVEL de cada banda y
      canal (80 números: 5 bandas × 16 canales). La variación no se repite: restar lo mismo a todos los segundos no
      cambia cuánto suben y bajan.
    - Copia debilitada: fondo + factor × (clip − fondo) (fondo_paciente/debiles.py) y se miden sus 160 medidas
      (y sus 80 de la diferencia, si el peldaño las usa).
"""

import json

import numpy as np
import pandas as pd

from tfm_comun.dataset.canales import CANALES_BIPOLARES_COMUNES
from tfm_comun.fondo_paciente.clips import cargar_fondo
from tfm_comun.fondo_paciente.debiles import debilitar
from tfm_comun.linea_base.medidas_clip import medidas_de_clips
from tfm_comun.linea_base.parametros import BANDAS_CLIP_HZ
from tfm_comun.listo_red.relleno import recortar
from tfm_comun.red.clips.carga import cargar_lfft

N_FONDO = len(BANDAS_CLIP_HZ) * len(CANALES_BIPOLARES_COMUNES)        # 80


def nombres_fondo(canales=CANALES_BIPOLARES_COMUNES):
    """Nombre de cada medida de la diferencia con lo normal: 'normal_delta_FP1-F7', ... (80)."""
    return [f'normal_{banda}_{canal}' for banda in BANDAS_CLIP_HZ for canal in canales]


def medidas_de_fondo(lfft, fondo):
    """Las 80 medidas (nivel de cada banda y canal) de clip − fondo. lfft (n, pasos, 16, 40); fondo (n, 16, 40)."""
    diferencia = np.asarray(lfft, dtype=np.float32) - np.asarray(fondo, dtype=np.float32)[:, None]
    return medidas_de_clips(diferencia, 'ninguna')[:, :N_FONDO]


def calcular_medidas_fondo(filas, ruta_clips, ruta_fondo, segundos=None, por_parte=4000, progreso=None):
    """Medidas de la diferencia con lo normal de unas filas (con 'ruta_clips' y 'fila'), en su orden: (n, 80).

    segundos: opcional, un número por fila para recortar el clip antes (el 💤 que entrena recortado, F02.06.TUSZ).
    """
    filas = filas.reset_index(drop=True)
    salida = np.empty((len(filas), N_FONDO), dtype=np.float32)
    partes = range(0, len(filas), por_parte)
    for a in (partes if progreso is None else progreso(partes)):
        parte = filas.iloc[a:a + por_parte]
        lfft = cargar_lfft(parte, ruta_clips)
        if segundos is not None:
            lfft = recortar(lfft, np.asarray(segundos)[a:a + len(parte)])
        salida[a:a + len(parte)] = medidas_de_fondo(lfft, cargar_fondo(parte, ruta_fondo))
    return salida


def medidas_debiles(copias, ruta_clips, ruta_fondo, normalizacion, con_fondo, por_parte=4000):
    """Las medidas de las copias debilitadas (filas con 'factor_debil'): (n, 160) o (n, 240) con lo normal."""
    copias = copias.reset_index(drop=True)
    ancho = 160 + (N_FONDO if con_fondo else 0)
    salida = np.empty((len(copias), ancho), dtype=np.float32)
    for a in range(0, len(copias), por_parte):
        parte = copias.iloc[a:a + por_parte]
        lfft = cargar_lfft(parte, ruta_clips).astype(np.float32)
        fondo = cargar_fondo(parte, ruta_fondo).astype(np.float32)
        debil = debilitar(lfft, fondo, parte.factor_debil.to_numpy(np.float32))
        m = [medidas_de_clips(debil, normalizacion)]
        if con_fondo:
            m.append(medidas_de_fondo(debil, fondo))
        salida[a:a + len(parte)] = np.concatenate(m, axis=1)
    return salida


def guardar_medidas_fondo(carpeta, corpus, medidas, origen):
    """Guarda las medidas de la diferencia (mismo orden que el índice de linea_base/almacen.py) y de dónde salen."""
    carpeta.mkdir(parents=True, exist_ok=True)
    np.save(carpeta / f'medidas_fondo_{corpus}.npy', medidas)
    (carpeta / f'origen_medidas_fondo_{corpus}.json').write_text(json.dumps(origen, indent=4, ensure_ascii=False, default=str),
                                                                 encoding='utf-8')


def leer_medidas_fondo(carpeta, corpus, n_clips, origen):
    """Las medidas guardadas si valen (mismo origen y tantas filas como clips); si no, None."""
    ruta, ruta_origen = carpeta / f'medidas_fondo_{corpus}.npy', carpeta / f'origen_medidas_fondo_{corpus}.json'
    if not (ruta.exists() and ruta_origen.exists()):
        return None
    guardado = json.loads(ruta_origen.read_text(encoding='utf-8'))
    if guardado != json.loads(json.dumps(origen, default=str)):
        return None
    m = np.load(ruta, mmap_mode='r')
    return m if len(m) == n_clips else None


def tabla_fondo_recortadas(entreno, ruta_clips, ruta_fondo):
    """Las medidas de la diferencia de las filas que entrenan recortadas: DataFrame (índice id_clip, 80 columnas)."""
    corto = entreno[(entreno.segundos < entreno.segundos_validos - 1e-6)].drop_duplicates('id_clip')
    if corto.empty:
        return pd.DataFrame(np.empty((0, N_FONDO), dtype=np.float32), index=pd.Index([], name='id_clip'))
    m = calcular_medidas_fondo(corto, ruta_clips, ruta_fondo, segundos=corto.segundos.to_numpy())
    return pd.DataFrame(m, index=pd.Index(corto.id_clip, name='id_clip'))
