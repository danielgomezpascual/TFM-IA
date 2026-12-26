"""Qué hace la crisis en la cabeza: cuánto crece cada canal, segundo a segundo, y qué ritmos suben (Fase 6).

Motivo para cambiar: que cambie cómo se mide lo que hace la crisis (los momentos, la ventana o la medida).

No mira ningún modelo: solo el EEG. Sirve para poner al lado lo que HACE la crisis y dónde MIRA el modelo.
La medida: cuánto crece UN ritmo frente a la calma de antes, en decibelios (dB). El ritmo es el que más sube en esa crisis.
    0 dB = igual · +3 dB = el doble · +10 dB = 10 veces más

Se mide en los CANALES (restas de dos electrodos vecinos), no en electrodos sueltos con referencia promedio. Con el promedio, una
crisis fuerte en un lado se cuela en todos los electrodos y parecería que se ha extendido sin que sea verdad. Para colorear la
cabeza, cada electrodo lleva la media de los canales que lo tocan (por_electrodo).

Por qué un ritmo y no la fuerza total: hay crisis en las que la señal es más floja que en calma y solo sube un ritmo. Con la fuerza
total, la cabeza saldría gris en plena crisis (visto en aaaaaiih_s006_t001 el 2026-12-26). Y la calma se resume con la MEDIANA de sus
segundos: así un movimiento suelto no manda.

    c = leer_crisis(ruta_edf, segundo)     la crisis que hay en ese segundo, con su calma
    c.ritmo_principal(desde, hasta)        qué ritmo sube más en ese trozo
    c.extension(ritmo)                     (canales x momentos) cómo se extiende
    c.aumento(desde, hasta, ritmo)         cuánto crece cada canal en un trozo
    c.ritmos(desde, hasta)                 cuánto crece cada ritmo, segundo a segundo
    c.origen(ritmo, carpeta_modelos)       dónde lo sitúa sLORETA dentro del cerebro (senal/fuentes.py)
"""

import mne
import numpy as np
import pandas as pd

from scipy.signal import stft

from tfm_comun.dataset.canales import CANALES_BIPOLARES_COMUNES
from tfm_comun.dataset.tusz.anotaciones import crisis_del_fichero
from tfm_comun.dataset.tusz.edf import leer_edf
from tfm_comun.senal.aumento_electrodos import electrodos_planos
from tfm_comun.senal.bandas import BANDAS_HZ
from tfm_comun.senal.filtrado import NOTCH_HZ
from tfm_comun.senal.fuentes import electrodos_con_posicion, origen_crisis
from tfm_comun.senal.tramos_origen import BASAL_MINIMO_S, recortar_inicio_plano, tramos_origen

VENTANA_S = 2                             # cada cabeza resume 2 segundos
MOMENTOS_S = (-10, 0, 2, 5, 10, 20)       # desde el inicio de la crisis; los que pasan de su final no se dibujan
TRAS_ACABAR_S = 5                         # la última cabeza: 5 s después de acabar
RITMOS_CABEZA = ('delta', 'theta', 'alfa', 'beta')      # sin gamma: se mezcla con el músculo
CANALES_ALTOS = 4                         # el ritmo que más sube: el de mayor media en sus 4 canales más altos
CALMA_CEREBRO_S = 30                      # el cerebro 3D se compara con 30 s de calma
MARGEN_S = 60                             # segundos que se leen antes y después de la crisis
EL_DOBLE_DB = 3.0                         # un canal "se enciende" si su potencia es al menos el doble que en calma


class CrisisLeida:
    """Una crisis de un EDF, con su calma de antes. Todos los segundos son del fichero, no de lo leído."""

    def __init__(self, raw, crisis, basal, nota_basal, otras):
        self.raw, self.crisis, self.basal, self.nota_basal, self.otras = raw, crisis, basal, nota_basal, otras
        self.leido_s = raw.first_samp / raw.info['sfreq']
        self.hasta_s = self.leido_s + raw.times[-1]
        self.planos = electrodos_planos(raw, self._en_leido(basal))
        eeg = electrodos_con_posicion(raw, self.planos).notch_filter(NOTCH_HZ, verbose='error')
        self.fs, donde = eeg.info['sfreq'], {e: i for i, e in enumerate(eeg.ch_names)}
        pares = [c.split('-') for c in CANALES_BIPOLARES_COMUNES]                          # los 16 que recibe el modelo
        pares = [(a, b) for a, b in pares if a in donde and b in donde]
        self.canales = [f'{a}-{b}' for a, b in pares]
        datos = eeg.filter(0.5, 45, verbose='error').get_data() * 1e6
        self._senal = np.stack([datos[donde[a]] - datos[donde[b]] for a, b in pares])
        self._calma = {r: self._nivel(*basal, r) for r in BANDAS_HZ}

    def _en_leido(self, tramo):
        return tramo[0] - self.leido_s, tramo[1] - self.leido_s

    def _nivel(self, desde, hasta, ritmo):
        """(canales,) la fuerza del ritmo en dB. Cada frecuencia pesa lo mismo y se coge el segundo del medio (la mediana)."""
        a, b = (int(round(s * self.fs)) for s in self._en_leido((desde, hasta)))
        n = int(self.fs)                                                                # trozos de 1 s, solapados a la mitad
        f, _, z = stft(self._senal[:, max(a, 0):b], self.fs, nperseg=n, noverlap=n // 2, boundary=None, padded=False)
        lo, hi = BANDAS_HZ[ritmo]
        db = 10 * np.log10(np.abs(z[:, (f >= max(lo, 1)) & (f < hi)]) ** 2 + 1e-12)
        return np.median(db, axis=-1).mean(axis=1)

    def aumento(self, desde, hasta, ritmo):
        """pd.Series {canal: dB}: cuánto más fuerte es ese ritmo que en calma."""
        return pd.Series(self._nivel(desde, hasta, ritmo) - self._calma[ritmo], index=self.canales, name='aumento (dB)')

    def ritmo_principal(self, desde, hasta):
        """El ritmo que más sube en ese trozo. No mira las marcas del anotador ni al modelo."""
        return max(RITMOS_CABEZA, key=lambda r: self.aumento(desde, hasta, r).nlargest(CANALES_ALTOS).mean())

    def momentos(self):
        """{título: (desde, hasta)} de cada cabeza. Se saltan los que caen en otra crisis o fuera de lo leído."""
        inicio, fin = self.crisis.inicio_s, self.crisis.fin_s
        titulo = lambda m: f'{-m} s antes' if m < 0 else 'empieza' if m == 0 else f'a los {m} s'
        t = {titulo(m): (inicio + m, inicio + m + VENTANA_S) for m in MOMENTOS_S if m <= 0 or inicio + m + VENTANA_S <= fin}
        t[f'{TRAS_ACABAR_S} s tras acabar'] = (fin + TRAS_ACABAR_S, fin + TRAS_ACABAR_S + VENTANA_S)
        libre = lambda a, b: all(b <= o.inicio_s or a >= o.fin_s for o in self.otras.itertuples())
        return {k: (a, b) for k, (a, b) in t.items() if a >= self.leido_s and b <= self.hasta_s and libre(a, b)}

    def extension(self, ritmo):
        """Una fila por canal y una columna por momento, en dB."""
        return pd.DataFrame({k: self.aumento(a, b, ritmo) for k, (a, b) in self.momentos().items()})

    def ritmos(self, desde, hasta):
        """Una fila por segundo y una columna por ritmo: cuánto crece frente a la calma (dB), de media en los canales."""
        desde, hasta = max(desde, self.leido_s), min(hasta, self.hasta_s)
        segundos = np.arange(np.ceil(desde), hasta - VENTANA_S)
        filas = [{r: self.aumento(s, s + VENTANA_S, r).mean() for r in BANDAS_HZ} for s in segundos]
        return pd.DataFrame(filas, index=pd.Index(segundos + VENTANA_S / 2, name='segundo'))

    def calma_tipica(self, ritmo):
        """(desde, hasta): los 30 s de la calma con la fuerza del medio en ese ritmo. Así un movimiento suelto no manda en el cerebro 3D."""
        desde, hasta = self.basal
        inicios = np.arange(desde, hasta - CALMA_CEREBRO_S + 1e-6, CALMA_CEREBRO_S / 3)
        if not len(inicios):
            return self.basal
        fuerza = [np.nanmedian(self._nivel(s, s + CALMA_CEREBRO_S, ritmo)) for s in inicios]
        elegida = float(inicios[np.argsort(fuerza)[len(fuerza) // 2]])
        return elegida, elegida + CALMA_CEREBRO_S

    def origen(self, ritmo, carpeta_modelos=None):
        """Lo de origen_crisis() (sLORETA, como en F01.03v) para los primeros segundos de esta crisis, solo en ese ritmo."""
        return origen_crisis(self.raw, self._en_leido(self.calma_tipica(ritmo)), self._en_leido(self.crisis.tramo_inicio), excluir=self.planos,
                             banda_hz=(max(BANDAS_HZ[ritmo][0], 1), BANDAS_HZ[ritmo][1]), carpeta_modelos=carpeta_modelos)


def leer_crisis(ruta_edf, segundo):
    """La crisis anotada que hay en ese segundo (o la más cercana). ValueError si no hay calma con la que compararla."""
    todas = crisis_del_fichero(ruta_edf).sort_values('inicio_s').reset_index(drop=True)
    lejos = np.maximum(todas.inicio_s - segundo, segundo - todas.fin_s).clip(lower=0)
    cual = int(lejos.to_numpy().argmin())
    cabecera = mne.io.read_raw_edf(ruta_edf, preload=False, verbose='error')
    inicio, basal, nota = tramos_origen(todas, cual, cabecera.n_times / cabecera.info['sfreq'])
    if basal is None:
        raise ValueError(nota)
    crisis = todas.iloc[cual].copy()
    crisis['tramo_inicio'] = inicio
    raw = leer_edf(ruta_edf, min(basal[0], crisis.inicio_s - MARGEN_S), max(basal[1], crisis.fin_s + MARGEN_S))
    basal = recortar_inicio_plano(raw.get_data(picks='eeg') * 1e6, raw.info['sfreq'], basal, raw.first_samp / raw.info['sfreq'])
    if basal[1] - basal[0] < BASAL_MINIMO_S:
        raise ValueError(f'quedan menos de {BASAL_MINIMO_S} s de calma con señal')
    return CrisisLeida(raw, crisis, basal, nota, todas.drop(index=cual))


def por_electrodo(aumento_db):
    """{electrodo: dB} para colorear la cabeza: la media de los canales que tocan cada electrodo."""
    v = aumento_db.dropna()
    toca = pd.DataFrame([(e, db) for canal, db in v.items() for e in canal.split('-')], columns=['electrodo', 'db'])
    return toca.groupby('electrodo').db.mean()


def encendidos(aumento_db):
    """(cuántos canales tienen al menos el doble de potencia que en calma, cuántos hay)."""
    v = aumento_db.dropna()
    return int((v >= EL_DOBLE_DB).sum()), len(v)
