"""Cómo contesta el clasificador (F05.33.TUSZ) a los 12 primeros segundos de una crisis con trozos tapados (F06.02.TUSZ).

Motivo para cambiar: que cambie el clasificador definitivo o cómo se le tapa el EEG.

Más sencillo que el detector: el clasificador solo mira esos 12 s, sin nada de lo de antes.
Se explica LA RESPUESTA QUE DIO, acierte o falle. Los puntos dicen cuánto empuja hacia ella:
    dijo focal o generalizada   cuánto más se parece a ese tipo que al otro. Dos partes: XGBoost y las redes
    dijo ausencia               cuánto pasa el especialista de su listón (0 puntos = justo en el listón). Una parte

    f = FicheroTipo(clasificador, ruta_edf, crisis)     lee el EDF una vez
    c = f.crisis(inicio_s, dice)                        una crisis: su señal y sus calmas
    c.puntos(clips)                                     (n, partes), hacia lo que dijo
    f.calmas_sueltas(cuantas)                           clips de calma, para ver qué contesta sin ninguna crisis delante
"""

import numpy as np

from tfm_comun.adaptador.log_fft import log_fft_clips
from tfm_comun.clasificacion.crisis_flojas import _leer
from tfm_comun.clasificacion.especialista_ausencias import medidas as medidas_especialista
from tfm_comun.clasificacion.examen_especialista import preguntar_a_los_5
from tfm_comun.clasificacion.modelos_pliegue import _prob_red, _prob_xgb
from tfm_comun.clasificacion.parametros import NORMALIZACION_CLASIFICACION
from tfm_comun.clasificacion.ritmo_ausencias import ritmo_de_clips
from tfm_comun.deteccion.ausencias.senal import limpiar_edf
from tfm_comun.explicabilidad import parametros as P
from tfm_comun.linea_base.medidas_clip import medidas_de_clips
from tfm_comun.linea_base.parametros import BANDAS_CLIP_HZ
from tfm_comun.senal.calidad import UMBRAL_PLANO_UV
from tfm_comun.senal.remuestreo import FS_OBJETIVO

FS, SEGUNDOS = int(FS_OBJETIVO), 12
NOMBRE = {'CF': 'focal', 'GN': 'generalizada', 'AB': 'ausencia'}
CONTRA = {'CF': 'generalizada', 'GN': 'focal', 'AB': 'otra crisis'}           # hacia dónde empuja lo que va en contra
PARTES = {'CF': ('XGBoost', 'redes'), 'GN': ('XGBoost', 'redes'), 'AB': ('especialista',)}
SALTO_CALMA_S, ARRANQUE_S = 2, 10                                             # los 10 primeros segundos no: el filtro aún arranca


def probabilidades(clasificador, clips):
    """{'XGBoost': (n, 3), 'redes': (n, 3), 'especialista': (n,)}. Focal, generalizada y ausencia; el especialista, con su listón en 0,5."""
    clips = np.asarray(clips, np.float32)
    segundos = np.full(len(clips), float(SEGUNDOS))
    lfft = log_fft_clips(clips, FS_OBJETIVO, segundos)
    x, modelos = medidas_de_clips(lfft, NORMALIZACION_CLASIFICACION), clasificador.modelos.values()
    return {'XGBoost': np.mean([_prob_xgb(m, x) for m in modelos], axis=0),
            'redes': np.mean([_prob_red(m, lfft, segundos, clasificador.dispositivo, clasificador.segundos_max) for m in modelos], axis=0),
            'especialista': preguntar_a_los_5(clasificador.especialistas, clasificador.listones, lfft, ritmo_de_clips(clips))}


def focal_o_generalizada(clasificador, clips):
    """(n, 2): XGBoost y las redes, en puntos. Positivo = generalizada; negativo = focal. No pregunta al especialista."""
    clips = np.asarray(clips, np.float32)
    segundos = np.full(len(clips), float(SEGUNDOS))
    lfft = log_fft_clips(clips, FS_OBJETIVO, segundos)
    x, modelos = medidas_de_clips(lfft, NORMALIZACION_CLASIFICACION), clasificador.modelos.values()
    partes = (np.mean([_prob_xgb(m, x) for m in modelos], axis=0),
              np.mean([_prob_red(m, lfft, segundos, clasificador.dispositivo, clasificador.segundos_max) for m in modelos], axis=0))
    cf, gn = (clasificador.clases.index(c) for c in ('CF', 'GN'))
    return np.stack([np.log(np.maximum(p[:, gn], 1e-12)) - np.log(np.maximum(p[:, cf], 1e-12)) for p in partes], axis=1)


def ausencia(clasificador, clips):
    """(n, 1): el especialista en ausencias, en puntos. 0 = justo en su listón."""
    clips = np.asarray(clips, np.float32)
    lfft = log_fft_clips(clips, FS_OBJETIVO, np.full(len(clips), float(SEGUNDOS)))
    p = np.clip(preguntar_a_los_5(clasificador.especialistas, clasificador.listones, lfft, ritmo_de_clips(clips)), 1e-12, 1 - 1e-12)
    return (np.log(p) - np.log1p(-p))[:, None]


class FicheroTipo:
    """Un EDF leído una sola vez, para explicar una o varias de sus crisis."""

    def __init__(self, clasificador, ruta_edf, crisis):
        """crisis: [(inicio_s, fin_s), ...], TODAS las del fichero. De ahí no se coge calma."""
        self.clasificador, self.ruta, self.prohibido = clasificador, ruta_edf, list(crisis)
        self.senal = limpiar_edf(ruta_edf)[0]
        self.desde = np.arange(ARRANQUE_S, self.senal.shape[1] / FS - SEGUNDOS, SALTO_CALMA_S, dtype=float)
        trozos = [self._trozo(s) for s in self.desde]
        con_senal = np.array([np.median(t.std(axis=1)) > UMBRAL_PLANO_UV for t in trozos], bool)
        self.desde, trozos = self.desde[con_senal], [t for t, v in zip(trozos, con_senal) if v]
        self.nivel = self._nivel(np.stack(trozos)) if trozos else np.empty((0, 80))

    def _trozo(self, segundo):
        a = int(round(segundo * FS))
        return self.senal[:, a:a + SEGUNDOS * FS]

    @staticmethod
    def _nivel(clips):
        """(n, 80): la fuerza de cada ritmo en cada canal."""
        lfft = log_fft_clips(clips, FS_OBJETIVO, np.full(len(clips), float(SEGUNDOS)))
        return medidas_de_clips(lfft, 'ninguna')[:, :len(BANDAS_CLIP_HZ) * clips.shape[1]]

    def _libres(self, margen):
        libre = np.ones(len(self.desde), bool)
        for a, b in self.prohibido:
            libre &= (self.desde + SEGUNDOS <= a - margen) | (self.desde >= b + margen)
        return np.flatnonzero(libre)

    def calmas(self, cuantas):
        """(inicios, margen, nivel): las `cuantas` calmas más típicas del fichero, sin solaparse, y la fuerza del medio de toda la calma."""
        for margen in P.MARGENES_CALMA_S:
            i = self._libres(margen)
            if not len(i):
                continue
            tipico = np.nanmedian(self.nivel[i], axis=0)
            lejos, elegidas = np.nanmean(np.abs(self.nivel[i] - tipico), axis=1), []
            for j in i[np.argsort(lejos, kind='stable')]:
                if all(abs(self.desde[j] - e) >= SEGUNDOS for e in elegidas):
                    elegidas.append(float(self.desde[j]))
                if len(elegidas) == cuantas:
                    return elegidas, margen, tipico
        raise ValueError(f'no hay {cuantas} trozos de calma en el fichero')

    def calmas_sueltas(self, cuantas):
        """Hasta `cuantas` clips de calma sin solaparse, repartidos por el fichero: (n, 16, muestras)."""
        for margen in P.MARGENES_CALMA_S[:2]:
            sueltas = []
            for j in self._libres(margen):
                if not sueltas or self.desde[j] - sueltas[-1] >= SEGUNDOS:
                    sueltas.append(self.desde[j])
            if sueltas:
                cogidas = np.unique(np.linspace(0, len(sueltas) - 1, min(cuantas, len(sueltas))).round().astype(int))
                return np.stack([self._trozo(sueltas[k]) for k in cogidas])
        raise ValueError('no hay calma a 20 s o más de las crisis')

    def crisis(self, inicio_s, dice, rellenos=P.N_RELLENOS + 1):
        return CrisisTapada(self, float(inicio_s), dice, rellenos)


class CrisisTapada:
    """Los 12 primeros segundos de una crisis y las calmas con las que se tapa."""

    def __init__(self, fichero, inicio_s, dice, rellenos):
        self.clasificador, self.dice = fichero.clasificador, dice
        clips, validos = _leer(fichero.ruta, [inicio_s], 'tusz')                # igual que la lee el clasificador
        if validos[0] < SEGUNDOS:
            raise ValueError(f'solo hay {validos[0]:.0f} s de EEG desde que empieza')
        self.senal = np.asarray(clips[0], np.float32)
        inicios, self.margen_calma, self._normal = fichero.calmas(rellenos)
        self.rellenos = [fichero._trozo(s) for s in inicios]

    def puntos(self, clips):
        """(n, partes): cuánto empuja cada parte del clasificador hacia lo que dijo."""
        if self.dice == 'AB':
            return ausencia(self.clasificador, clips)
        return focal_o_generalizada(self.clasificador, clips) * (1 if self.dice == 'GN' else -1)

    def medidas(self):
        """(las 160 de XGBoost, las 175 del especialista), para SHAP."""
        lfft = log_fft_clips(self.senal[None], FS_OBJETIVO, np.array([float(SEGUNDOS)]))
        return medidas_de_clips(lfft, NORMALIZACION_CLASIFICACION)[0], medidas_especialista(lfft, ritmo_de_clips(self.senal[None]))[0]

    def subida_por_canal(self):
        """(16,) cuánto más fuerte es cada canal que en la calma del medio. Es mirar solo el tamaño, sin ningún modelo."""
        sube = (FicheroTipo._nivel(self.senal[None])[0] - self._normal).reshape(len(BANDAS_CLIP_HZ), -1)
        return np.nan_to_num(np.nanmean(sube, axis=0))
