"""La ficha de UN aviso de la predicción: todas sus figuras, una detrás de otra (F06.03.CHB).

Motivo para cambiar: que cambie qué figuras lleva la ficha de un aviso o en qué orden van.

    f = FichaAviso(...)
    for nombre, fig in f.figuras(tope):    en orden y numeradas:
        nota         la nota minuto a minuto, el aviso y la crisis
        cabezas      qué cambia, dónde mira el modelo y dónde empieza la crisis que llegó después
        eeg          lo que mira, sobre el EEG de ese minuto
        ritmos       cómo cambia cada ritmo y cuánto pone en la nota (SHAP)
        extension    cómo se extiende la crisis que llegó después
        cerebro      de dónde parece venir esa crisis
    En una falsa alarma no hay crisis: salen solo las cuatro primeras.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from tfm_comun.explicabilidad.ficha import _cerebro
from tfm_comun.explicabilidad.figuras_aviso import dibujar_cabezas_aviso, dibujar_nota, dibujar_ritmos_aviso
from tfm_comun.explicabilidad.figuras_crisis import dibujar_cerebros, dibujar_extension
from tfm_comun.explicabilidad.figuras_deteccion import dibujar_momento
from tfm_comun.explicabilidad.predictor_tapado import BLOQUE_S
from tfm_comun.explicabilidad.propagacion import CrisisLeida
from tfm_comun.prediccion.umbrales_chbmit import SOP_S, SPH_S
from tfm_comun.visual.numeros import decimal


@dataclass
class FichaAviso:
    nombre: str
    fichero: str
    detalle: str                   # una línea sobre lo que contestó el modelo
    inicio_edf_s: float            # en qué segundo del EDF empieza el minuto explicado
    fin_s: float                   # cuándo acaba ese minuto, en el reloj del niño
    linea: pd.DataFrame            # de predictor_tapado.seguir()
    liston: float
    senal: np.ndarray              # (16, muestras) el EEG del minuto
    fs: int
    mapa: np.ndarray               # (16, 12): cuánto pesa cada casilla de 5 s
    cambia: pd.DataFrame           # de predictor_tapado.cambio()
    shap: pd.Series                # de shap_ritmos.por_ritmo()
    crisis_s: float = None         # cuándo empieza la crisis, en el reloj del niño. None en una falsa alarma
    crisis: CrisisLeida = None     # la crisis que llegó después, si se ha podido leer
    fichero_crisis: str = ''
    ritmo_crisis: str = ''         # el que más sube en los primeros segundos de la crisis
    extension: pd.DataFrame = None # cómo se extiende
    sin_crisis: str = ''           # por qué no hay figuras de la crisis
    cerebro: dict = None
    sin_cerebro: str = ''

    @property
    def ritmo(self):
        """El ritmo que más ha cambiado en el minuto, suba o baje."""
        return self.cambia.abs().mean().idxmax()

    @property
    def peso(self):
        return pd.Series(self.mapa.sum(axis=1), index=self.cambia.index)

    def leer_crisis(self, leer, ruta_edf, segundo, carpeta_modelos=None):
        """La crisis que llegó después, y su cerebro 3D. Si algo no se puede calcular, la ficha sale sin ello y dice por qué."""
        try:
            self.crisis = leer(ruta_edf, segundo)
            c = self.crisis.crisis
            self.ritmo_crisis = self.crisis.ritmo_principal(c.inicio_s, min(c.fin_s, c.inicio_s + 12))
            self.extension = self.crisis.extension(self.ritmo_crisis)
        except Exception as error:
            self.crisis, self.sin_crisis = None, f'{type(error).__name__}: {error}'
            return self
        try:
            self.cerebro = _cerebro(self.nombre, self.crisis, self.ritmo_crisis, carpeta_modelos)
        except Exception as error:
            self.sin_cerebro = f'{type(error).__name__}: {error}'
        return self

    def figuras(self, tope):
        cero = self.fin_s if self.crisis_s is None else self.crisis_s
        eje_x = 'minutos desde el aviso' if self.crisis_s is None else 'minutos hasta la crisis'
        ventana = None if self.crisis_s is None else (-(SPH_S + SOP_S) / 60, -SPH_S / 60)
        linea, minuto = self.linea.assign(x=(self.linea.t_s - cero) / 60), (self.fin_s - cero) / 60
        pie = f'{self.fichero} · {self.detalle}'
        partes = [('nota', 'La nota, minuto a minuto', lambda t: dibujar_nota(linea, self.liston, minuto, ventana, t, f'{pie} · recuadro: el minuto explicado', eje_x)),
                  ('cabezas', 'Qué cambia y dónde mira el modelo', lambda t: dibujar_cabezas_aviso(
                      self.cambia[self.ritmo], self.ritmo, self.peso, list(self.peso.index), self.extension['empieza'] if self.crisis is not None else None,
                      self.ritmo_crisis if self.crisis is not None else '', t, pie)),
                  ('eeg', 'Lo que mira el modelo, sobre el EEG de ese minuto', lambda t: dibujar_momento(
                      self.senal, self.fs, self.mapa, np.zeros(self.mapa.shape, bool), t, pie, tope, self.inicio_edf_s, con_cabeza=False, modelo='el modelo', hacia=('calma', 'aviso'), por_columna=BLOQUE_S)),
                  ('ritmos', 'Qué ritmos cambian y cuáles pesan', lambda t: dibujar_ritmos_aviso(linea, self.shap, minuto, ventana, t, pie, eje_x))]
        if self.crisis is not None:
            c = self.crisis.crisis
            partes.append(('extension', 'La crisis que llegó después: cómo se extiende', lambda t: dibujar_extension(
                self.extension, t, f'{self.fichero_crisis} · ritmo {self.ritmo_crisis} · dura {decimal(c.duracion_s, 0)} s · {self.crisis.nota_basal}')))
        if self.cerebro:
            partes.append(('cerebro', 'La crisis que llegó después: de dónde parece venir', lambda t: dibujar_cerebros(
                [self.cerebro], t, f'{self.fichero_crisis} · ritmo {self.ritmo_crisis} · primeros segundos frente a la calma · gris: menos del 60 % del máximo')))
        for numero, (nombre, titulo, dibujar) in enumerate(partes, 1):
            yield nombre, dibujar(f'{self.nombre.capitalize()} · {numero}. {titulo}')
