"""La ficha de UNA crisis: todas sus figuras, una detrás de otra (Fase 6).

Motivo para cambiar: que cambie qué figuras lleva la ficha o en qué orden van.

    f = hacer_ficha(...)                  calcula todo lo de una crisis
    for nombre, fig in f.figuras(tope):   sus figuras, en orden y numeradas:
        extension       cómo se extiende por la cabeza
        tres_cabezas    qué hace la crisis, dónde la marcó el anotador y dónde mira el modelo
        eeg             lo mismo sobre el EEG, canal a canal y segundo a segundo
        ritmos          qué ritmo sube cuando sube la nota
        cerebro         de dónde parece venir (falta si no se ha podido calcular: el motivo, en f.sin_cerebro)
        firma           solo si se le ha puesto f.firma (firma_ausencia.py): por qué saltó la firma de punta-onda
        lo que haya en f.extras: figuras propias de un modelo, al final

Los cálculos están en propagacion.py y senal/fuentes.py; los dibujos, en figuras_crisis.py y figuras_deteccion.py. El mapa del modelo llega ya hecho.
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from tfm_comun.explicabilidad.comparar import acierta_canales
from tfm_comun.explicabilidad.figuras_crisis import dibujar_cerebros, dibujar_extension, dibujar_ritmos, dibujar_tres_cabezas
from tfm_comun.explicabilidad.figuras_deteccion import dibujar_firma, dibujar_momento
from tfm_comun.explicabilidad.propagacion import EL_DOBLE_DB, MARGEN_S, CrisisLeida, leer_crisis
from tfm_comun.senal.fuentes import resumen_por_region
from tfm_comun.visual.cerebro import VISTAS, capturas_cerebro, limites_color
from tfm_comun.visual.numeros import decimal

VISTAS_FICHA = ('izquierda', 'derecha', 'arriba')


@dataclass
class Ficha:
    """Todo lo de una crisis, ya calculado."""

    nombre: str                    # 'focal', 'generalizada', 'ausencia'...
    fichero: str
    crisis: CrisisLeida
    clip: tuple                    # (desde, hasta): los segundos que se explican
    ritmo: str                     # el que más sube en el clip
    extension: pd.DataFrame        # canales x momentos (dB)
    crece: pd.Series               # cuánto crece cada canal en el clip (dB)
    senal: np.ndarray              # (canales, muestras): el EEG del clip
    fs: int
    mapa: np.ndarray               # (canales, segundos): cuánto pesa cada casilla para el modelo, en puntos
    marcas: np.ndarray             # (canales, segundos): True donde el anotador marcó crisis
    ritmos: pd.DataFrame           # segundos x ritmos (dB)
    nota: pd.DataFrame             # segundo, nota y suena
    cerebro: dict = None           # {'nombre', 'capturas', 'limites', 'region', 'crece_db'}, o None
    sin_cerebro: str = ''          # por qué no hay cerebro
    detalle: str = ''              # una línea sobre lo que contestó el modelo
    firma: dict = None             # lo de datos_firma() (firma_ausencia.py), solo en las ausencias
    modelo: str = 'el detector'    # quién mira
    hacia: tuple = ('calma', 'crisis')     # (en contra, a favor): lo que significa el color del mapa
    extras: list = field(default_factory=list)     # [(nombre, título, función título -> figura)]

    @property
    def marca(self):
        """Qué parte del clip está marcada como crisis cada canal (0-1)."""
        return pd.Series(self.marcas.mean(axis=1), index=self.crece.index)

    @property
    def peso(self):
        """Cuánto pesa cada canal para el modelo."""
        return pd.Series(self.mapa.sum(axis=1), index=self.crece.index)

    @property
    def acierto(self):
        """Si pesan más los canales marcados que los demás: 1 es perfecto y 0,5 es el azar. NaN si están marcados todos o ninguno."""
        return acierta_canales(self.peso.to_numpy(), (self.marca > 0).to_numpy())

    def figura_tres_cabezas(self, titulo):
        a = self.acierto
        cuanto = 'está marcada toda la cabeza: no hay con qué comparar' if np.isnan(a) else f'acierto de canales {decimal(a)} (1 es perfecto y 0,5 es tirar una moneda)'
        return dibujar_tres_cabezas(self.crece, self.ritmo, self.marca, self.peso, list(self.peso.index), titulo,
                                    f'{self.fichero} · segundos {decimal(self.clip[0], 0)} a {decimal(self.clip[1], 0)}, los mismos en las tres · {cuanto}', self.modelo, self.hacia[0])

    def figuras(self, tope):
        """(nombre, figura), una a una, en orden y numeradas. tope: el rojo más fuerte del mapa sobre el EEG; el mismo en todas las fichas para poder compararlas."""
        c, basal, quien = self.crisis.crisis, self.crisis.basal, self.nombre.capitalize()
        partes = [('extension', 'Cómo se extiende por la cabeza', lambda t: dibujar_extension(
                      self.extension, t, f'{self.fichero} · ritmo {self.ritmo} · {c.tipo}, dura {decimal(c.duracion_s, 0)} s · frente a {decimal(basal[1] - basal[0], 0)} s de calma ({self.crisis.nota_basal})')),
                  ('tres_cabezas', '¿El modelo mira donde está la crisis?', self.figura_tres_cabezas),
                  ('eeg', 'Lo que mira el modelo, sobre el EEG', lambda t: dibujar_momento(
                      self.senal, self.fs, self.mapa, self.marcas, t, f'{self.fichero} · {self.detalle}', tope, self.clip[0], con_cabeza=False, modelo=self.modelo, hacia=self.hacia)),
                  ('ritmos', 'Qué ritmos suben' if self.nota is None else 'Qué ritmo sube cuando sube la nota', lambda t: dibujar_ritmos(
                      self.ritmos, self.nota, (c.inicio_s, c.fin_s), self.clip, t, f'{self.fichero} · fondo rosa: la crisis anotada · recuadro: los segundos explicados'))]
        if self.cerebro:
            partes.append(('cerebro', 'De dónde parece venir', lambda t: dibujar_cerebros(
                [self.cerebro], t, f'{self.fichero} · ritmo {self.ritmo} · primeros segundos frente a la calma · gris: menos del 60 % del máximo')))
        if self.firma:
            partes.append(('firma', 'Por qué saltó la firma de punta-onda', lambda t: dibujar_firma(**self.firma, titulo=t)))
        for numero, (nombre, titulo, dibujar) in enumerate(partes + self.extras, 1):
            yield nombre, dibujar(f'{quien} · {numero}. {titulo}')


def _cerebro(nombre, crisis, ritmo, carpeta_modelos):
    origen = crisis.origen(ritmo, carpeta_modelos)
    if np.percentile(origen['cociente_db'], 99.5) < EL_DOBLE_DB:
        raise ValueError(f'al empezar la crisis, el ritmo {ritmo} no llega al doble en ningún sitio')
    limites = limites_color(origen['cociente_db'])
    maximo, _ = resumen_por_region(origen['cociente_db'], origen['vertices'], origen['subjects_dir'], limites['fmin'])
    return {'nombre': nombre.capitalize(), 'capturas': capturas_cerebro(origen, limites, vistas={v: VISTAS[v] for v in VISTAS_FICHA}), 'limites': limites,
            'region': f"máximo: {'' if maximo['lóbulo'] in ('cíngulo', 'ínsula') else 'lóbulo '}{maximo['lóbulo']}, hemisferio {maximo['hemisferio']}", 'crece_db': maximo['aumento (dB)']}


def hacer_ficha(nombre, fichero, ruta_edf, clip, senal, fs, mapa, marcas, canales, nota, detalle='', carpeta_modelos=None, con_cerebro=True,
                modelo='el detector', hacia=('calma', 'crisis')):
    """La ficha de la crisis que hay en el clip. ValueError si no hay calma con la que compararla.

    clip: (desde, hasta), los segundos explicados. senal: su EEG (canales, muestras). mapa y marcas: (canales, segundos), lo que pesa y lo que marcó el anotador.
    nota: tabla con segundo, nota (0-1) y suena, de todo el fichero, o None si el modelo no pone nota a cada momento. detalle: una línea sobre lo que contestó el modelo.
    con_cerebro=False: sin el cerebro 3D, que es lo más lento.
    """
    crisis = leer_crisis(ruta_edf, sum(clip) / 2)
    ritmo, inicio, fin = crisis.ritmo_principal(*clip), float(crisis.crisis.inicio_s), float(crisis.crisis.fin_s)
    ritmos = crisis.ritmos(inicio - MARGEN_S, fin + MARGEN_S)
    f = Ficha(nombre, fichero, crisis, tuple(clip), ritmo, crisis.extension(ritmo), crisis.aumento(*clip, ritmo).reindex(list(canales)), senal, fs, mapa, marcas, ritmos,
              None if nota is None else nota[nota.segundo.between(ritmos.index.min(), ritmos.index.max())], detalle=detalle, modelo=modelo, hacia=tuple(hacia))
    if con_cerebro:
        try:
            f.cerebro = _cerebro(nombre, crisis, ritmo, carpeta_modelos)
        except Exception as error:                                  # el 3D es un extra: si falla, la ficha sale sin él y dice por qué
            f.sin_cerebro = f'{type(error).__name__}: {error}'
    return f
