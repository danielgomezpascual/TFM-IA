"""
La entrada común del sistema: abre un EDF de cualquiera de los corpus y deja los 16 canales comunes a 256 Hz, en µV.

Motivo para cambiar: que haya que entender un corpus (o un aparato) nuevo.

En sencillo, es un traductor que va delante de los modelos:
    1. Mira los NOMBRES de los canales y decide en qué formato está escrito el EDF.
    2. Comprueba que se pueden formar los 16 canales comunes. Si falta alguno, dice cuál: no se lo inventa.
    3. Limpia la señal con las funciones de siempre: F02.02 (montaje, µV, 256 Hz, filtro) y el adaptador F02.05 (16 canales, agujas).

Para añadir un corpus: una clase más con estos métodos y una línea en FORMATOS. Lo demás no se toca.
    canales_que_faltan(nombres)  -> cuáles de los 16 no se pueden formar con esos canales
    es_suyo(nombre_fichero)      -> si el fichero se llama como los de ese corpus
    paciente_de(nombre_fichero)  -> de quién es
    leer(ruta, desde_s, hasta_s) -> el trozo de EDF, sin tocar
    limpiar(raw)                 -> (señal (16 x muestras) a 256 Hz en µV, qué canales son válidos)
    marcas(ruta)                 -> las crisis que marcó el neurólogo, o None si el EDF no las trae al lado
"""

import re
from dataclasses import dataclass, field
from pathlib import Path

import mne
import numpy as np
import pandas as pd

from tfm_comun.adaptador.agujas import quitar_agujas
from tfm_comun.adaptador.canales import elegir_canales, indices_canales
from tfm_comun.adaptador.cortes import cortar
from tfm_comun.adaptador.ventana import agujas_de
from tfm_comun.clasificacion.parametros import CALENTAR_DESPLAZADOS_S
from tfm_comun.dataset.canales import CANALES_BIPOLARES_COMUNES
from tfm_comun.dataset.chbmit import canales as canales_chb
from tfm_comun.dataset.chbmit import edf as edf_chb
from tfm_comun.dataset.chbmit import ficheros as ficheros_chb
from tfm_comun.dataset.tusz import anotaciones as anotaciones_tusz
from tfm_comun.dataset.tusz import canales as canales_tusz
from tfm_comun.dataset.tusz import edf as edf_tusz
from tfm_comun.pruebas_entrada.canales import bipolares_chbmit
from tfm_comun.senal import preprocesado
from tfm_comun.senal.remuestreo import FS_OBJETIVO

CANALES = list(CANALES_BIPOLARES_COMUNES)


class FormatoTUSZ:
    """🏥 TUSZ: un canal por electrodo ('EEG FP1-REF'). Los 16 canales salen restando electrodos."""

    corpus = 'tusz'

    @staticmethod
    def canales_que_faltan(nombres):
        electrodos = {canales_tusz.limpiar_nombre_canal(n) for n in nombres}
        return [c for c in CANALES if not set(c.split('-')) <= electrodos]

    @staticmethod
    def es_suyo(fichero):
        return bool(re.fullmatch(r'[a-z]{8}_s\d{3}_t\d{3}', fichero))

    @staticmethod
    def paciente_de(fichero):
        return fichero.split('_')[0]

    @staticmethod
    def leer(ruta, desde_s=None, hasta_s=None):
        return edf_tusz.leer_edf(ruta, desde_s, hasta_s)

    @staticmethod
    def limpiar(raw):
        senal, validos = preprocesado.preprocesar_raw(raw)                          # F02.02: 22 canales
        return elegir_canales(senal, 'tusz'), np.asarray(validos)[indices_canales('tusz')]

    @staticmethod
    def marcas(ruta):
        if not all(Path(ruta).with_suffix(s).exists() for s in ('.csv', '.csv_bi')):
            return None
        return anotaciones_tusz.crisis_del_fichero(ruta)


class FormatoCHBMIT:
    """🧒 CHB-MIT: los canales ya vienen restados ('FP1-F7'). Tres ficheros de chb12 vienen por electrodos y se restan."""

    corpus = 'chbmit'

    @staticmethod
    def canales_que_faltan(nombres):
        limpios = {canales_chb.limpiar_nombre_canal(n) for n in nombres}
        sueltos = {re.sub(r'-(CS2|REF)$', '', n) for n in limpios}
        sueltos = {canales_chb.ERRATAS_NOMBRE.get(n, n) for n in sueltos if '-' not in n}
        return [c for c, suyo in zip(CANALES, canales_chb.CANALES_COMUNES_CHBMIT) if suyo not in limpios and not set(suyo.split('-')) <= sueltos]

    @staticmethod
    def es_suyo(fichero):
        return bool(re.match(r'chb\d{2}', fichero))

    @staticmethod
    def paciente_de(fichero):
        return ficheros_chb.paciente_de(fichero)

    @staticmethod
    def leer(ruta, desde_s=None, hasta_s=None):
        return edf_chb.leer_edf(ruta, desde_s, hasta_s)

    @staticmethod
    def limpiar(raw):
        senal, validos = bipolares_chbmit(raw, canales_chb.CANALES_COMUNES_CHBMIT)  # no se para si falta un canal: lo dice
        senal = np.nan_to_num(senal * preprocesado.VOLTIOS_A_MICROVOLTIOS, nan=0.0)
        return elegir_canales(preprocesado.preprocesar(senal, raw.info['sfreq'], validos), 'chbmit'), validos

    @staticmethod
    def marcas(ruta):
        return None                                                                 # decidido: aquí no se usan (no llevan el tipo)


FORMATOS = [FormatoTUSZ, FormatoCHBMIT]


@dataclass
class Entrada:
    """Lo que se sabe de un EDF antes de dárselo a los modelos."""

    ruta: Path
    fichero: str
    formato: type                          # FormatoTUSZ, FormatoCHBMIT o None si no se reconoce
    paciente: str
    duracion_s: float
    fs: float
    faltan: list = field(default_factory=list)      # cuáles de los 16 canales no se pueden formar
    conocido: bool = True                  # el fichero se llama como los de su corpus
    marcas: pd.DataFrame = None            # las crisis del neurólogo, o None
    agujas_hz: list = field(default_factory=list)
    quitados: list = field(default_factory=list)    # canales del EDF quitados a propósito, para probar

    @property
    def corpus(self):
        return self.formato.corpus if self.formato else None

    @property
    def completa(self):
        """True si los 16 canales se pueden formar."""
        return self.formato is not None and not self.faltan


def reconocer(nombres):
    """(formato, canales que faltan) según los nombres de los canales: gana el formato con el que se forman más.

    Si no se forma ninguno con ningún formato, el formato es None: no se sabe leer ese EDF.
    """
    faltan = {f: f.canales_que_faltan(nombres) for f in FORMATOS}
    mejor = min(FORMATOS, key=lambda f: len(faltan[f]))
    return (None, CANALES) if len(faltan[mejor]) == len(CANALES) else (mejor, faltan[mejor])


def abrir(ruta_edf, paciente=None, quitar_canales=()):
    """Mira un EDF sin leer la señal: formato, paciente, duración, canales que faltan y marcas del neurólogo.

    paciente: solo si el nombre del fichero no lo dice. quitar_canales: nombres de canales del EDF que se tratan como si no
    estuvieran, para probar qué hace el sistema con un electrodo suelto.
    """
    ruta = Path(ruta_edf)
    raw = mne.io.read_raw_edf(ruta, preload=False, verbose='error')
    desconocidos = set(quitar_canales) - set(raw.ch_names)
    assert not desconocidos, f'Estos canales no están en el EDF: {sorted(desconocidos)}'
    formato, faltan = reconocer([c for c in raw.ch_names if c not in quitar_canales])
    fichero, conocido = ruta.stem, bool(formato and formato.es_suyo(ruta.stem))
    paciente = paciente or (formato.paciente_de(fichero) if conocido else fichero)
    return Entrada(ruta, fichero, formato, paciente, raw.n_times / raw.info['sfreq'], float(raw.info['sfreq']), faltan, conocido,
                   formato.marcas(ruta) if formato else None, list(agujas_de(formato.corpus, paciente)) if conocido else [], list(quitar_canales))


def leer_senal(entrada, desde_s=None, hasta_s=None):
    """(señal, leido_desde_s): los 16 canales comunes, limpios, a 256 Hz y en µV. Sin desde_s ni hasta_s, el EDF entero.

    Los canales que faltan quedan a 0 y están apuntados en entrada.faltan: con ellos a 0 no se llama a ningún modelo.
    """
    assert entrada.formato, f'No sé leer {entrada.ruta.name}: no reconozco sus canales.'
    raw = entrada.formato.leer(entrada.ruta, desde_s, hasta_s)
    if entrada.quitados:
        de_origen = mne.io.read_raw_edf(entrada.ruta, preload=False, verbose='error').ch_names
        raw.drop_channels([raw.ch_names[de_origen.index(c)] for c in entrada.quitados])
    senal, _ = entrada.formato.limpiar(raw)
    return quitar_agujas(senal, FS_OBJETIVO, entrada.agujas_hz), raw.first_samp / raw.info['sfreq']


def leer_clips(entrada, desde_s, clip_s):
    """(clips (n, 16, muestras), segundos válidos): un clip de clip_s segundos desde cada segundo pedido.

    La duración la pide el MODELO, no el corpus. Se leen además unos segundos de antes, para que el filtro ya haya arrancado.
    """
    desde_s = np.asarray(desde_s, float)
    senal, leido = leer_senal(entrada, max(0.0, desde_s.min() - CALENTAR_DESPLAZADOS_S), desde_s.max() + clip_s + 1)
    desde = desde_s - leido
    validos = np.minimum(clip_s, senal.shape[1] / FS_OBJETIVO - desde)
    return cortar(senal, FS_OBJETIVO, pd.DataFrame({'desde_s': desde, 'segundos_validos': validos}), clip_s), validos
