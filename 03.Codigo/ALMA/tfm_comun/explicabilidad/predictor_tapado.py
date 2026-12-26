"""Cómo contesta la GRU de un niño (F03.24.CHB / F03.27.CHB) a un minuto de EEG con trozos tapados (F06.03.CHB).

Motivo para cambiar: que cambie el modelo de predicción o cómo se le tapa el EEG.

La GRU no recibe la señal: recibe la fuerza de cada frecuencia, segundo a segundo (60 segundos x 16 canales x 40 frecuencias). Como cada
segundo se calcula solo con ese segundo, cambiar aquí un trozo por calma es lo mismo que cambiarlo en el EEG.
Un minuto tiene 960 casillas de 1 segundo, demasiadas para probarlas: se juntan de 5 en 5 segundos y quedan 192, como en F06.01.TUSZ.

    calmas_tipicas(lffts, cuantas)       qué minutos de calma son los más normales
    m = MinutoTapado(modelo, lfft, rellenos)
    m.puntos(clips)                      la nota en puntos, con la forma que piden explicar() y fiabilidad() (tapar.py)
    m.puntos_lfft(lffts)                 lo mismo, con los minutos tal cual: la que pide por_ritmo() (shap_ritmos.py)
    cambio(lfft, calma)                  cuánto sube o baja cada ritmo en cada canal, en dB. Sin ningún modelo
    seguir(...)                          la nota y los ritmos, minuto a minuto, en un rato largo
"""

import warnings

import numpy as np
import pandas as pd

from tfm_comun.dataset.canales import CANALES_BIPOLARES_COMUNES as CANALES
from tfm_comun.linea_base.medidas_clip import columnas_banda, medidas_de_clips
from tfm_comun.linea_base.parametros import BANDAS_CLIP_HZ
from tfm_comun.prediccion.personal.preparar import leer_edf_entero
from tfm_comun.pruebas_entrada.filtros import filtrar_banda
from tfm_comun.pruebas_entrada.lectura import FS, leer_trozo

MINUTO_S, BLOQUE_S, N_FRECUENCIAS = 60, 5, 40
FS_TAPAR = BLOQUE_S * N_FRECUENCIAS                 # para tapar.py, un "segundo" es un bloque: 5 s x 40 frecuencias


def a_puntos(nota):
    """De nota (0-1) a puntos: 0 = 50 %, 1,4 = 80 % (el listón), 2,2 = 90 %."""
    p = np.clip(np.asarray(nota, float), 1e-9, 1 - 1e-9)
    return np.log(p) - np.log1p(-p)


def _nivel(lffts):
    """(n, 80): la fuerza de cada ritmo en cada canal."""
    return medidas_de_clips(lffts, 'ninguna')[:, :len(BANDAS_CLIP_HZ) * len(CANALES)]


def calmas_tipicas(lffts, cuantas):
    """Las posiciones de los `cuantas` minutos más parecidos al del medio. No mira la nota del modelo."""
    nivel = _nivel(lffts)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', category=RuntimeWarning)
        lejos = np.nanmean(np.abs(nivel - np.nanmedian(nivel, axis=0)), axis=1)
    vale = np.flatnonzero(np.isfinite(lejos))
    if len(vale) < cuantas:
        raise ValueError(f'no hay {cuantas} minutos de calma')
    return vale[np.argsort(lejos[vale], kind='stable')[:cuantas]]


def _tumbar(lfft):
    """(60, 16, 40) -> (16, 2400): cada canal seguido, como si fuera una señal."""
    return np.asarray(lfft, np.float32).transpose(1, 0, 2).reshape(len(CANALES), -1)


class MinutoTapado:
    """Un minuto y los minutos de calma con los que se tapa."""

    def __init__(self, modelo, lfft, rellenos):
        self.modelo, self.lfft, self.rellenos_lfft = modelo, np.asarray(lfft, np.float32), [np.asarray(r, np.float32) for r in rellenos]
        self.senal, self.rellenos = _tumbar(lfft), [_tumbar(r) for r in rellenos]

    def puntos_lfft(self, lffts):
        return a_puntos(self.modelo.puntuar(np.asarray(lffts, np.float32), np.full(len(lffts), float(MINUTO_S))))

    def puntos(self, clips):
        """(n, 1). clips: (n, 16, 2400), lo que devuelve tapar.aplicar()."""
        clips = np.asarray(clips, np.float32).reshape(len(clips), len(CANALES), MINUTO_S, N_FRECUENCIAS)
        return self.puntos_lfft(clips.transpose(0, 2, 1, 3))[:, None]


def cambio(lfft, calma):
    """Tabla (canales x ritmos) en dB: cuánto cambia frente al minuto de calma del medio. calma: (n, 60, 16, 40)."""
    ahora, normal = _nivel(np.asarray(lfft)[None])[0], np.nanmedian(_nivel(calma), axis=0)
    return pd.DataFrame(20 * (ahora - normal).reshape(len(BANDAS_CLIP_HZ), len(CANALES)).T, index=CANALES, columns=list(BANDAS_CLIP_HZ))


def seguir(modelo, edfs, ruta_de, desde_s, hasta_s, calma):
    """Una fila por minuto entre desde_s y hasta_s (en el reloj del niño): t_s (cuándo acaba), nota y cuánto cambia cada ritmo (dB, media de los canales).

    edfs: los del niño (file, t_inicio_s, duracion_s). Los minutos sin grabar o sin señal no salen.
    """
    normal, partes = np.nanmedian(_nivel(calma), axis=0), []
    for f in edfs[(edfs.t_inicio_s < hasta_s) & (edfs.t_inicio_s + edfs.duracion_s > desde_s)].itertuples():
        filas, lfft = leer_edf_entero(ruta_de[f.file], modelo.ficha['agujas_hz'])
        fin = f.t_inicio_s + filas.inicio_edf_s + filas.segundos_validos
        vale = (~filas.plano & (fin > desde_s) & (fin <= hasta_s)).to_numpy(bool)
        if vale.any():
            db = 20 * (_nivel(lfft[vale]) - normal).reshape(int(vale.sum()), len(BANDAS_CLIP_HZ), len(CANALES))
            partes.append(pd.DataFrame(np.nanmean(db, axis=2), columns=list(columnas_banda())).assign(t_s=fin[vale].to_numpy(), nota=modelo.puntuar(lfft[vale], filas.segundos_validos[vale])))
    if not partes:
        raise ValueError('no hay nada grabado en ese rato')
    return pd.concat(partes, ignore_index=True).sort_values('t_s').reset_index(drop=True)


def senal_del_minuto(ruta_edf, inicio_edf_s, agujas_hz=()):
    """(16, 60 x fs) en µV: el EEG del minuto, con la misma limpieza que ve el modelo. Solo para dibujarlo."""
    senal, validos, leido = leer_trozo('chbmit', ruta_edf, inicio_edf_s, inicio_edf_s + MINUTO_S)
    limpia = filtrar_banda(senal, FS, 'estrecha', validos, agujas_hz)[:len(CANALES)]
    a = int(round((inicio_edf_s - leido) * FS))
    return limpia[:, a:a + MINUTO_S * int(FS)]
