"""Cómo contesta el detector definitivo (F04.25.TUSZ) a un clip con trozos tapados (F06.01.TUSZ).

Motivo para cambiar: que cambie qué entra en el detector.

Se tapa la SEÑAL, no las medidas. XGBoost recibe 594 medidas y muchas salen directamente del EEG (el ritmo, por ejemplo). Si
se taparan solo las frecuencias, seguiría viendo la crisis por otro lado. Así que se tapa el EEG y se vuelve a medir todo, con las
mismas funciones de siempre.
Lo que pasó ANTES del clip (lo normal del paciente y cómo estaba hace 12, 24 y 36 s) no se toca: sigue siendo el de verdad.

    f = FicheroTapado(detector, ruta_edf, prohibido)     lee el EDF una vez
    c = f.clip(segundo)                                  un momento: su señal, su pasado y sus rellenos de calma
    c.puntos(clips)                                      (n, 2): la red y XGBoost, en puntos, media de los 5 detectores

Los PUNTOS (logit): 0 puntos = 50 % de crisis; +2,2 = 90 %; +4,6 = 99 %. Se usan porque cerca del 100 % la nota casi no se mueve.
"""

import numpy as np
import pandas as pd
import torch

from tfm_comun.deteccion.ausencias.senal import limpiar_edf
from tfm_comun.deteccion.calma.red import clips_y_fondo
from tfm_comun.deteccion.continuo.parametros import CLIP_S, SALTO_S
from tfm_comun.deteccion.continuo.recorrer import clips_de_segundos, cortes_salto, por_segundo
from tfm_comun.deteccion.ritmo import parametros as PR
from tfm_comun.deteccion.ritmo.medidas import columnas, medidas_nuevas
from tfm_comun.deteccion.ritmo.recorrer import DENTRO_S, INICIO_S
from tfm_comun.deteccion.ritmo.ventanas import ritmo, ventanas_en
from tfm_comun.explicabilidad import parametros as P
from tfm_comun.linea_base.medidas_clip import medidas_de_clips, nombres_medidas
from tfm_comun.linea_base.parametros import BANDAS_CLIP_HZ
from tfm_comun.red.clips.en_memoria import ClipsEnMemoria
from tfm_comun.red.general.parametros import LOTE_PUNTUAR
from tfm_comun.senal.remuestreo import FS_OBJETIVO

FS, SEGUNDOS = int(FS_OBJETIVO), int(CLIP_S)
PARTES = ('red', 'XGBoost')
NOMBRES = nombres_medidas() + columnas()                              # las 594 medidas, en el orden en que las recibe XGBoost


def a_puntos(probabilidad):
    """De nota (0-1) a puntos (logit)."""
    p = np.clip(np.asarray(probabilidad, float), 1e-15, 1 - 1e-15)
    return np.log(p) - np.log1p(-p)


class FicheroTapado:
    """Un EDF leído una sola vez, para explicar uno o varios de sus momentos."""

    def __init__(self, detector, ruta_edf, prohibido=()):
        """prohibido: [(inicio_s, fin_s), ...], las crisis y alarmas del fichero. De ahí no se coge calma."""
        self.detector, self.senal, self.prohibido = detector, limpiar_edf(ruta_edf)[0], list(prohibido)
        cortes = cortes_salto(self.senal.shape[1] / FS_OBJETIVO)
        self.desde = cortes.desde_s.to_numpy(float)[cortes.segundos_validos.to_numpy(float) >= CLIP_S]
        assert len(self.desde), 'El fichero no tiene ningún clip entero de 12 s.'
        self.clips, self.fondo = clips_y_fondo(self.senal, self.desde, np.full(len(self.desde), float(CLIP_S)), detector.fondo_global)
        self.medidas = medidas_de_clips(self.clips, detector.normalizacion).astype(np.float32)

    def _fila(self, segundo):
        return int(round((max(float(segundo), INICIO_S) - INICIO_S) / SALTO_S))

    def _calmas(self, segundo, cuantas):
        """(inicios, margen): las `cuantas` calmas del fichero, sin solaparse, más parecidas a lo normal del paciente en ESE momento.

        "Lo normal" es lo mismo que usa el detector: la mediana de los 10 min anteriores. Una calma de después de la crisis
        no sirve si el EEG se ha quedado distinto: el detector la vería rara y taparla no sería tapar.
        """
        n_nivel = len(BANDAS_CLIP_HZ) * self.senal.shape[0]
        normal = medidas_de_clips(np.repeat(self.fondo[self._fila(segundo)][None, None], SEGUNDOS, axis=1), self.detector.normalizacion)[0, :n_nivel]
        for margen in P.MARGENES_CALMA_S:
            libre = np.abs(self.desde - segundo) >= CLIP_S
            for a, b in self.prohibido:
                libre &= (self.desde + CLIP_S <= a - margen) | (self.desde >= b + margen)
            i = np.flatnonzero(libre)
            lejos = np.nanmean(np.abs(self.medidas[i, :n_nivel] - normal), axis=1) if len(i) else np.empty(0)
            elegidas = []
            for j in i[np.argsort(lejos, kind='stable')]:
                if all(abs(self.desde[j] - e) >= CLIP_S for e in elegidas):
                    elegidas.append(float(self.desde[j]))
                if len(elegidas) == cuantas:
                    return elegidas, margen
        raise ValueError(f'no hay {cuantas} trozos de calma en el fichero')

    def clip(self, segundo, rellenos=P.N_RELLENOS + 1):
        return ClipTapado(self, float(segundo), rellenos)


class ClipTapado:
    """Un momento de 12 s: su señal, su pasado y las calmas con las que se tapa."""

    def __init__(self, fichero, segundo, rellenos):
        self.f, self.detector, self.segundo = fichero, fichero.detector, segundo
        fila = fichero._fila(segundo)
        assert abs(fichero.desde[fila] - segundo) < 1e-6, f'El detector no examina ningún clip que empiece en el segundo {segundo}.'
        trozo = lambda s: fichero.senal[:, int(round(s * FS)):int(round(s * FS)) + SEGUNDOS * FS]
        self.senal, self.fondo = trozo(segundo), fichero.fondo[fila]
        self.inicios_calma, self.margen_calma = fichero._calmas(segundo, rellenos)
        self.rellenos = [trozo(s) for s in self.inicios_calma]
        # El pasado, que no se tapa: las medidas de hace 12, 24 y 36 s y el ritmo de hace 12 s
        self.medidas_antes = [fichero.medidas[[fichero._fila(segundo - s)]] for s in PR.RETRASOS_S]
        antes = max(segundo - PR.RETRASOS_S[0], INICIO_S)
        self.ritmo_antes = np.stack([ventanas_en(fichero.senal, FS, np.array([antes + x])) for x in DENTRO_S], axis=1).astype(np.float16).astype(np.float32)

    def entradas(self, clips):
        """(lo que recibe la red (n, 12, 16, 40), lo que recibe XGBoost (n, 594)) de unos clips (n, 16, muestras)."""
        clips = np.asarray(clips, np.float32)
        n, canales = len(clips), clips.shape[1]
        lfft_s, energia, _ = por_segundo(clips.transpose(1, 0, 2).reshape(canales, -1))
        lfft = clips_de_segundos(lfft_s, energia, np.arange(n) * float(CLIP_S), np.full(n, float(CLIP_S)))
        m = medidas_de_clips(lfft, self.detector.normalizacion).astype(np.float32)
        ventana = int(PR.VENTANA_S * FS)
        r = np.stack([ritmo(clips[:, :, int(x * FS):int(x * FS) + ventana], FS) for x in DENTRO_S], axis=1).astype(np.float16).astype(np.float32)
        repetir = lambda a: np.repeat(a, n, axis=0)
        return lfft, np.concatenate([m, medidas_nuevas(m, [repetir(a) for a in self.medidas_antes], r, repetir(self.ritmo_antes))], axis=1)

    def notas(self, clips):
        """(n, 5, 2): la nota (0-1) de la red y de XGBoost de cada uno de los 5 detectores."""
        lfft, x = self.entradas(clips)
        n = len(lfft)
        filas = pd.DataFrame({'patient': 'x', 'clase': 'interictal', 'peso': 1.0, 'segundos': np.full(n, float(CLIP_S))})
        fondo, salida = np.repeat(self.fondo[None], n, axis=0), np.empty((n, len(self.detector.redes), 2))
        for i, (k, r) in enumerate(self.detector.redes.items()):
            datos = ClipsEnMemoria(lfft, filas, 'ictal', 'global', self.detector.dispositivo, en_dispositivo=False, globales=r['globales'], fondo=fondo, entrada='eeg_y_fondo')
            with torch.no_grad():
                de_redes = [torch.cat([torch.sigmoid(red(*datos.lote(np.arange(a, min(n, a + LOTE_PUNTUAR)))[:2]).double()).cpu() for a in range(0, n, LOTE_PUNTUAR)]).numpy()
                            for red in r['redes']]
            salida[:, i, 0] = np.mean(de_redes, axis=0)
            salida[:, i, 1] = self.detector.xgboost[k].predict_proba(x)[:, 1]
        return salida

    def puntos(self, clips):
        """(n, 2): la red y XGBoost en puntos, de media en los 5 detectores."""
        return a_puntos(self.notas(clips)).mean(axis=1)

    def subida_por_canal(self):
        """(16,) cuánto ha subido la fuerza de cada canal frente a lo normal del paciente. Es mirar solo el tamaño, sin ningún modelo."""
        lfft, _ = self.entradas(self.senal[None])
        return np.nan_to_num(np.nanmean(np.asarray(lfft[0], np.float32) - np.asarray(self.fondo, np.float32)[None], axis=(0, 2)))
