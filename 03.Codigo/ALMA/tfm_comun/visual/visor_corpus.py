"""
Lo que el visor necesita saber de cada corpus: qué pacientes y ficheros hay, y cómo se lee su señal.

Motivo para cambiar: que se añada un corpus al visor o cambie lo que se lee de uno.
Las dos clases tienen los mismos métodos, así el visor no sabe con qué corpus trabaja. Para añadir otro corpus:
una clase más con estos métodos y una línea en CORPUS_VISOR.

    pacientes(split, solo_con_crisis) -> lista (texto, paciente) para el desplegable
    ficheros(paciente)                -> lista (texto, fichero) para el desplegable
    abrir(fichero)                    -> ruta, crisis, fs, duracion_s y montaje (sin leer la señal)
    leer(ruta, inicio_s, fin_s)       -> Raw de MNE con solo ese trozo
    originales(raw)                   -> todos los canales de EEG, sin filtrar (µV)
    originales_comunes(raw)           -> solo los 16 canales comunes, sin filtrar (µV): lo comparable con el adaptador
    limpia(raw)                       -> la señal de F02.02, que es lo que entra en el adaptador
"""

import numpy as np

from tfm_comun.adaptador.canales import elegir_canales
from tfm_comun.dataset.canales import CANALES_BIPOLARES_COMUNES
from tfm_comun.dataset.chbmit import anotaciones as anotaciones_chb
from tfm_comun.dataset.chbmit import catalogo as catalogo_chb
from tfm_comun.dataset.chbmit import edf as edf_chb
from tfm_comun.dataset.chbmit import ficheros as ficheros_chb
from tfm_comun.dataset.chbmit import preprocesado as preprocesado_chb
from tfm_comun.dataset.chbmit.canales import CANALES_COMUNES_CHBMIT
from tfm_comun.dataset.chbmit.tramo import canales_comunes
from tfm_comun.dataset.tusz import anotaciones as anotaciones_tusz
from tfm_comun.dataset.tusz import catalogo as catalogo_tusz
from tfm_comun.dataset.tusz import edf as edf_tusz
from tfm_comun.dataset.tusz import ficheros as ficheros_tusz
from tfm_comun.senal import preprocesado as preprocesado_tusz
from tfm_comun.senal.montaje import montaje_tcp, senal_tcp
from tfm_comun.visual.iconos import icono_etiqueta

UV = 1e6   # MNE da la señal en voltios; el visor trabaja en µV


class CorpusTUSZ:
    """🏥 TUSZ: con particiones y tipo de crisis. Viene en referencial: el montaje bipolar se calcula restando."""

    corpus = 'tusz'
    tiene_particiones = True
    tiene_electrodos = True                      # electrodos sueltos: se pueden dibujar cabezas y buscar el origen
    nombres_comunes = list(CANALES_BIPOLARES_COMUNES)

    def __init__(self):
        self.inventario = catalogo_tusz.leer_inventario()

    def pacientes(self, split, solo_con_crisis):
        tabla = catalogo_tusz.resumen_pacientes(self.inventario, split)
        if solo_con_crisis:
            tabla = tabla[tabla.n_crisis > 0]
        return [(f'{p} · {f.n_crisis} crisis · {f.n_ficheros} ficheros · {f.horas:.1f} h · '
                 + ' '.join(icono_etiqueta(t) for t in f.tipos), p) for p, f in tabla.iterrows()]

    def ficheros(self, paciente):
        return [(f'{f.session}_{f.token} · {f.montage} · {f.edf_dur_s / 60:.0f} min · {f.n_seiz_events_bi} crisis'
                 + (f" ({' '.join(icono_etiqueta(t) for t in f.labels.split(';'))})" if f.labels else ''), f.file)
                for f in catalogo_tusz.ficheros_paciente(self.inventario, paciente).itertuples()]

    def abrir(self, fichero):
        fila = self.inventario[self.inventario.file == fichero].iloc[0]
        ruta = ficheros_tusz.buscar_edf(fichero)
        return {'ruta': ruta, 'crisis': anotaciones_tusz.crisis_del_fichero(ruta), 'fs': fila.fs,
                'duracion_s': fila.edf_dur_s, 'montaje': fila.montage}

    def leer(self, ruta, inicio_s, fin_s):
        return edf_tusz.leer_edf(ruta, inicio_s, fin_s)

    def originales(self, raw):
        tcp = montaje_tcp(raw)
        return tcp.get_data() * UV, tcp.ch_names

    def originales_comunes(self, raw):
        return elegir_canales(senal_tcp(raw)[0] * UV, self.corpus)

    def limpia(self, raw):
        return preprocesado_tusz.preprocesar_raw(raw)[0]


class CorpusCHBMIT:
    """🧒 CHB-MIT: sin particiones ni tipo de crisis. Viene ya en bipolar (3 ficheros de chb12, en referencial)."""

    corpus = 'chbmit'
    tiene_particiones = False
    tiene_electrodos = False
    nombres_comunes = list(CANALES_COMUNES_CHBMIT)

    def __init__(self):
        self.inventario = catalogo_chb.leer_inventario()

    def pacientes(self, split, solo_con_crisis):
        tabla = catalogo_chb.resumen_pacientes(self.inventario)
        if solo_con_crisis:
            tabla = tabla[tabla.n_crisis > 0]
        return [(f'{p} · {int(f.n_crisis)} crisis · {int(f.n_ficheros)} ficheros · {f.horas:.1f} h', p)
                for p, f in tabla.iterrows()]

    def ficheros(self, paciente):
        # Los ficheros con crisis, marcados con ⚡: en CHB-MIT son pocos entre muchos
        return [(f'{f.file} · {f.duracion_s / 60:.0f} min · {f.n_crisis} crisis' + (' ⚡' if f.n_crisis else ''), f.file)
                for f in catalogo_chb.ficheros_paciente(self.inventario, paciente).itertuples()]

    def abrir(self, fichero):
        fila = self.inventario[self.inventario.file == fichero].iloc[0]
        ruta = ficheros_chb.buscar_edf(fichero)
        return {'ruta': ruta, 'crisis': anotaciones_chb.crisis_del_fichero(ruta), 'fs': fila.fs,
                'duracion_s': fila.duracion_s, 'montaje': fila.montaje}

    def leer(self, ruta, inicio_s, fin_s):
        return edf_chb.leer_edf(ruta, inicio_s, fin_s)

    def originales(self, raw):
        nombres = [c for c, tipo in zip(raw.ch_names, raw.get_channel_types()) if tipo == 'eeg']
        return raw.get_data(picks=nombres) * UV, nombres

    def originales_comunes(self, raw):
        return np.asarray(canales_comunes(raw) * UV)

    def limpia(self, raw):
        return preprocesado_chb.preprocesar_raw(raw)[0]


CORPUS_VISOR = {'tusz': CorpusTUSZ, 'chbmit': CorpusCHBMIT}
