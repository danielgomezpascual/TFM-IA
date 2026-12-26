"""
La zona donde empiezan las crisis de cada niño, aprendida SOLO de sus crisis de estudio.

Motivo para cambiar: que cambie cómo se decide dónde empieza una crisis.

En sencillo: en los primeros 10 s de una crisis, ¿en qué canales sube más la señal frente al minuto de antes? Se hace la media
de las crisis de estudio y la zona son los 3 canales que más suben. La crisis del examen nunca entra: sería ver la respuesta.
Es una aproximación: el EEG de superficie no siempre enseña dónde nace la crisis.
"""

import numpy as np
import pandas as pd

from tfm_comun.dataset.chbmit.canales import CANALES_COMUNES_CHBMIT as CANALES
from tfm_comun.prediccion.neurologo import parametros as P
from tfm_comun.pruebas_entrada.filtros import filtrar_banda
from tfm_comun.pruebas_entrada.lectura import FS, leer_trozo
from tfm_comun.pruebas_entrada.medidas import log_fft_segundos

IZQUIERDA, DERECHA = [0, 1, 2, 3, 8, 9, 10, 11], [4, 5, 6, 7, 12, 13, 14, 15]      # parejas: el mismo sitio en cada lado
ESPEJO = dict(zip(IZQUIERDA + DERECHA, DERECHA + IZQUIERDA))


def subida_al_empezar(ruta_edf, inicio_s, duracion_s, agujas_hz=()):
    """Cuánto sube cada canal (log10) en el inicio de una crisis frente al minuto de antes: (16,)."""
    dura = max(2, int(min(P.INICIO_S, duracion_s)))
    desde = max(0.0, inicio_s - P.ANTES_S[0])
    senal, validos, leido = leer_trozo('chbmit', ruta_edf, desde, inicio_s + dura)
    limpia = filtrar_banda(senal, FS, 'estrecha', validos, agujas_hz)[:len(CANALES)]
    a, n = int(round((desde - leido) * FS)), int(inicio_s + dura - desde)
    trozo = limpia[:, a:a + int(n * FS)]
    n = trozo.shape[1] // int(FS)
    espectro, f = log_fft_segundos(trozo[None, :, :n * int(FS)], FS, [n])
    potencia = np.nanmean(espectro[0][..., (f >= P.BANDA_FOCO_HZ[0]) & (f < P.BANDA_FOCO_HZ[1])], axis=-1)      # (canales, s)
    crisis = int(round(inicio_s - desde))
    return np.nanmean(potencia[:, crisis:crisis + dura], axis=1) - np.nanmedian(potencia[:, :max(crisis - P.ANTES_S[1], 1)], axis=1)


def subidas_de_todas(crisis, ruta_edf_de, agujas_por_nino, progreso=None):
    """Una fila por crisis útil (patient, pliegue, file) y una columna por canal con su subida."""
    filas = list(crisis[['patient', 'pliegue', 'file', 'inicio_s', 'duracion_s']].itertuples(index=False))
    salida = []
    for c in (filas if progreso is None else progreso(filas, desc='crisis')):
        s = subida_al_empezar(ruta_edf_de[c.file], c.inicio_s, c.duracion_s, agujas_por_nino.get(c.patient, ()))
        salida.append({'patient': c.patient, 'pliegue': int(c.pliegue), 'file': c.file, **dict(zip(CANALES, s))})
    return pd.DataFrame(salida)


def zona(subidas, nino, ronda=None, al_reves=False):
    """Los 3 canales (posiciones) donde más suben las crisis del niño, sin la de la ronda. al_reves: donde menos."""
    s = subidas[subidas.patient.eq(nino) & (subidas.pliegue.ne(ronda) if ronda is not None else True)]
    orden = np.argsort(-np.nan_to_num(s[CANALES].to_numpy(float).mean(axis=0), nan=-9))
    return sorted((orden[-P.CANALES_FOCO:] if al_reves else orden[:P.CANALES_FOCO]).tolist())


def resumen_zonas(subidas):
    """Por niño: su zona con todas las crisis, de qué lado es y en cuántas crisis se repite (2 de 3 canales iguales)."""
    filas = {}
    for nino, g in subidas.groupby('patient'):
        z = zona(subidas, nino)
        iguales = [len(set(np.argsort(-f)[:P.CANALES_FOCO]) & set(z)) >= 2 for f in np.nan_to_num(g[CANALES].to_numpy(float), nan=-9)]
        izq = sum(c in IZQUIERDA for c in z)
        filas[nino] = {'zona de inicio': ' · '.join(CANALES[c] for c in z),
                       'lado': 'izquierdo' if izq == len(z) else 'derecho' if izq == 0 else 'los dos',
                       'crisis': len(g), 'crisis que empiezan ahí': sum(iguales)}
    return pd.DataFrame(filas).T.rename_axis('niño')
