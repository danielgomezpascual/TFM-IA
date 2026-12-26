"""
Visor de EEG interactivo para Jupyter: eliges corpus, paciente y fichero, y ves su EEG con las crisis marcadas.

Motivo para cambiar: que cambien los controles del visor (qué se puede elegir y cómo se navega).
Aquí solo se conectan las piezas con controles de ipywidgets:
    - Lo propio de 🏥 TUSZ y 🧒 CHB-MIT (listas, lectura, canales) está en visual/visor_corpus.py.
    - Lo que hace el adaptador con la ventana, en adaptador/ventana.py (con las funciones reales de F02.02 y F02.05).
    - El dibujo, en visual/trazado_eeg.py (original) y visual/comparar_adaptador.py (original frente a adaptador).

Qué se puede ver (control "Ver"):
    - Los dos:   los 16 canales comunes, original | adaptador, y debajo la log-FFT (lo que recibe la red).
    - Original:  todos los canales del fichero, sin tocar (o con el filtro del TFM, si se marca).
    - Adaptador: solo la señal adaptada y su log-FFT.

Paneles extra, solo en 🏥 TUSZ (necesitan electrodos sueltos y CHB-MIT viene ya restado de dos en dos):
    - 📊 Frecuencias (casilla): espectro de la ventana, ritmo dominante y una cabeza por banda (panel_frecuencias.py).
    - 🧠 ¿Dónde se origina? (botón): cabeza con el aumento de potencia por electrodo al inicio de la crisis
      (panel_origen.py) y, si está el 3D, el cerebro con sLORETA, como en F01.03v (fuentes.py y cerebro.py).

Para que vaya rápido con cualquier fichero (hay EDF de varias horas):
    - No se lee el fichero entero: en cada dibujo se lee del disco SOLO la ventana que se ve
      (+ MARGEN_FILTRO_S antes, para que el filtro arranque fuera de la figura y no deje un eco al principio).
    - La duración y la frecuencia salen del inventario de F01.01, sin abrir el EDF.
    - La figura se manda al notebook como PNG a DPI_PANTALLA (menos peso que a la resolución por defecto).

Uso (en un notebook):
    VisorEEG().mostrar()
"""

import importlib.util
import io

import ipywidgets as w
import matplotlib.pyplot as plt
from IPython.display import Image, clear_output, display

from tfm_comun.adaptador.normalizacion import normalizar
from tfm_comun.adaptador.parametros import clip_s
from tfm_comun.adaptador.ventana import adaptar_ventana, agujas_de
from tfm_comun.dataset.tusz.particiones import SPLITS
from tfm_comun.entorno.rutas import RUTA_MODELOS_CABEZA
from tfm_comun.senal.aumento_electrodos import aumento_por_electrodo, electrodos_planos
from tfm_comun.senal.espectro import espectro
from tfm_comun.senal.filtrado import PASO_BANDA_HZ, filtrar
from tfm_comun.senal.fuentes import ELECTRODOS_EXCLUIDOS
from tfm_comun.senal.remuestreo import FS_OBJETIVO
from tfm_comun.senal.tramos_origen import recortar_inicio_plano, tramos_origen
from tfm_comun.visual.cabeza import POSICIONES_1020
from tfm_comun.visual.comparar_adaptador import centrar, figura_log_fft, figura_original_adaptador
from tfm_comun.visual.colores import COLORES_ESQUEMA
from tfm_comun.visual.iconos import ICONO_SPLIT, NOMBRE_CORPUS, con_corpus, icono_etiqueta
from tfm_comun.visual.panel_frecuencias import figura_frecuencias
from tfm_comun.visual.panel_origen import figura_aumento_electrodos
from tfm_comun.visual.trazado_eeg import dibujar_trazado
from tfm_comun.visual.visor_corpus import CORPUS_VISOR

VENTANAS_S = [10, 12, 20, 30, 60]      # segundos que se ven a la vez (12 y 60 = un clip de TUSZ y de CHB-MIT)
ESCALAS_UV = [20, 50, 100, 200, 500]   # µV entre canales
SEGUNDOS_ANTES_CRISIS = 5              # al saltar a una crisis, cuántos segundos de antes se ven
MARGEN_FILTRO_S = 10                   # segundos que se leen antes de la ventana para que el filtro se asiente
DPI_PANTALLA = 80                      # resolución de la imagen que se manda al notebook
HAY_3D = importlib.util.find_spec('pyvista') is not None   # el cerebro 3D necesita pyvista (como en F01.03v)
NORMALIZACIONES_VISOR = [('ninguna (lo que se guarda en F02.05)', 'ninguna'), ('clip', 'clip'),
                         ('clip y canal', 'clip_canal')]   # 'paciente' no: necesita la media de todo el paciente


class VisorEEG:
    """Controles + figura. Cada vez que cambia algo se lee del disco solo la ventana visible y se dibuja."""

    def __init__(self):
        self.lectores = {}      # cada corpus se prepara la primera vez que se elige
        self.datos = None       # el lector del corpus elegido (visor_corpus.py)
        self.ruta, self.fs, self.duracion_s, self.crisis = None, None, None, None

        self.corpus = w.ToggleButtons(options=[(con_corpus(c), c) for c in CORPUS_VISOR], value='tusz',
                                      description='Corpus')
        self.ver = w.ToggleButtons(options=[('Los dos', 'dos'), ('Original', 'original'), ('Adaptador', 'adaptador')],
                                   value='dos', description='Ver')
        self.normalizacion = w.Dropdown(options=NORMALIZACIONES_VISOR, value='ninguna', description='Normalizar',
                                        layout=w.Layout(width='380px'))
        self.split = w.ToggleButtons(options=[(f'{ICONO_SPLIT[s]} {s}', s) for s in SPLITS], value='dev',
                                     description='Partición')
        self.solo_con_crisis = w.Checkbox(value=True, description='Solo pacientes con crisis', indent=False)
        self.paciente = w.Dropdown(description='Paciente', layout=w.Layout(width='620px'))
        self.fichero = w.Dropdown(description='Fichero', layout=w.Layout(width='620px'))
        self.ir_a_crisis = w.Dropdown(description='Ir a crisis', layout=w.Layout(width='620px'))
        self.inicio = w.FloatSlider(description='Inicio (s)', step=1, continuous_update=False, readout_format='.0f',
                                    layout=w.Layout(width='620px'))
        self.atras = w.Button(description='◀', layout=w.Layout(width='50px'), tooltip='Ventana anterior')
        self.adelante = w.Button(description='▶', layout=w.Layout(width='50px'), tooltip='Ventana siguiente')
        self.ventana = w.Dropdown(options=VENTANAS_S, value=20, description='Ventana (s)')
        self.escala = w.Dropdown(options=ESCALAS_UV, value=100, description='Escala (µV)')
        self.filtro = w.Checkbox(value=False, indent=False,
                                 description=f'Original con filtro {PASO_BANDA_HZ[0]}-{PASO_BANDA_HZ[1]} Hz + notch')
        self.ver_frecuencias = w.Checkbox(value=True, indent=False, description='📊 Frecuencias y cabezas por banda')
        self.boton_origen = w.Button(description='🧠 ¿Dónde se origina esta crisis?', layout=w.Layout(width='280px'),
                                     tooltip='La crisis elegida en "Ir a crisis" o, si no hay, la que se ve')
        self.info = w.HTML()
        self.salida = w.Output()
        self.salida_origen = w.Output()

        self.corpus.observe(lambda _: self._cambiar_corpus(), 'value')
        self.split.observe(lambda _: self._rellenar_pacientes(), 'value')
        self.solo_con_crisis.observe(lambda _: self._rellenar_pacientes(), 'value')
        self.paciente.observe(lambda _: self._rellenar_ficheros(), 'value')
        self.fichero.observe(lambda _: self._abrir_fichero(), 'value')
        self.ir_a_crisis.observe(lambda _: self._saltar_a_crisis(), 'value')
        for control in (self.inicio, self.ventana, self.escala, self.filtro, self.ver_frecuencias,
                        self.ver, self.normalizacion):
            control.observe(lambda _: self._dibujar(), 'value')
        self.atras.on_click(lambda _: self._mover(-1))
        self.adelante.on_click(lambda _: self._mover(+1))
        self.boton_origen.on_click(lambda _: self._mostrar_origen())

    def mostrar(self):
        """Pinta los controles y la figura en el notebook, y abre el primer paciente de 🟡 dev."""
        display(w.VBox([
            self.corpus,
            w.HBox([self.split, self.solo_con_crisis]),
            self.paciente, self.fichero, self.ir_a_crisis,
            w.HBox([self.atras, self.inicio, self.adelante]),
            self.ver,
            w.HBox([self.ventana, self.escala, self.filtro, self.normalizacion]),
            w.HBox([self.ver_frecuencias, self.boton_origen]),
            self.info, self.salida, self.salida_origen,
        ]))
        self._cambiar_corpus()

    def _cambiar_corpus(self):
        """Prepara el corpus elegido y enseña solo los controles que tienen sentido en él."""
        nombre = self.corpus.value
        with self.salida:
            if nombre not in self.lectores:
                self.lectores[nombre] = CORPUS_VISOR[nombre]()
            self.datos = self.lectores[nombre]
        self.split.layout.display = None if self.datos.tiene_particiones else 'none'
        for control in (self.ver_frecuencias, self.boton_origen):
            control.layout.display = None if self.datos.tiene_electrodos else 'none'
        self._rellenar_pacientes()

    # --- Listas de los desplegables -------------------------------------------------------------------------

    def _rellenar_pacientes(self):
        """Pacientes del corpus (y partición) elegidos: 'aaaaaajy · 12 crisis · 4 ficheros · 1.3 h · 🟥 fnsz (♦️)'."""
        self.paciente.options = self.datos.pacientes(self.split.value, self.solo_con_crisis.value)

    def _rellenar_ficheros(self):
        """EDF del paciente: 's001_t000 · 02_tcp_le · 29 min · 2 crisis (🟥 fnsz (♦️))'."""
        if self.paciente.value is None:
            self.fichero.options = []
            return
        self.fichero.options = self.datos.ficheros(self.paciente.value)

    # --- Fichero y navegación -------------------------------------------------------------------------------

    def _abrir_fichero(self):
        """Busca el EDF y lee sus crisis (sin leer la señal). Duración y frecuencia salen del inventario."""
        if self.fichero.value is None:
            return
        self.salida_origen.clear_output()
        # Dentro de "with self.salida", si algo falla el error se ve debajo del visor (si no, se perdería)
        with self.salida:
            abierto = self.datos.abrir(self.fichero.value)
            self.ruta, self.crisis = abierto['ruta'], abierto['crisis']
            self.fs, self.duracion_s = abierto['fs'], abierto['duracion_s']

        self.ir_a_crisis.options = [('—', None)] + [
            (f'{i + 1} · {icono_etiqueta(c.tipo)} · {c.inicio_s:.0f} s → {c.fin_s:.0f} s ({c.duracion_s:.0f} s)', i)
            for i, c in enumerate(self.crisis.itertuples())]
        self.info.value = (f'<b>{self.fichero.value}</b> · {self.duracion_s / 60:.1f} min · {self.fs:.0f} Hz · '
                           f'{abierto["montaje"]} · {len(self.crisis)} crisis')
        primera_crisis = self.crisis.inicio_s.min() - SEGUNDOS_ANTES_CRISIS if len(self.crisis) else 0
        nuevo_inicio = float(round(max(0, primera_crisis)))
        with self.inicio.hold_trait_notifications():   # cambiar max y value sin dibujar dos veces
            self.inicio.max = max(0, self.duracion_s - self.ventana.value)
            cambia = self.inicio.value != nuevo_inicio
            self.inicio.value = nuevo_inicio
        if not cambia:
            self._dibujar()

    def _saltar_a_crisis(self):
        """Pone el inicio unos segundos antes de la crisis elegida."""
        if self.ir_a_crisis.value is not None:
            self.inicio.value = float(round(max(0, self.crisis.inicio_s.iloc[self.ir_a_crisis.value]
                                                - SEGUNDOS_ANTES_CRISIS)))

    def _mover(self, sentido):
        """Avanza (+1) o retrocede (-1) una ventana entera."""
        self.inicio.value = min(self.inicio.max, max(0, self.inicio.value + sentido * self.ventana.value))

    # --- Lectura del trozo y dibujo -------------------------------------------------------------------------

    def _leer_ventana(self, inicio_s, fin_s):
        """Lee del disco solo [inicio - margen, fin]. Devuelve el Raw y cuántos segundos de margen sobran delante."""
        raw = self.datos.leer(self.ruta, inicio_s - MARGEN_FILTRO_S, fin_s)
        return raw, max(0.0, inicio_s - raw.first_samp / raw.info['sfreq'])

    def _dibujar(self):
        """Lee la ventana elegida, dibuja lo que pide "Ver" y lo manda al notebook como PNG."""
        if self.ruta is None:
            return
        self.inicio.max = max(0, self.duracion_s - self.ventana.value)
        with self.salida:
            desde_s = self.inicio.value
            raw, margen_s = self._leer_ventana(desde_s, desde_s + self.ventana.value)
            titulo = f'{NOMBRE_CORPUS[self.corpus.value]} · {self.fichero.value} · paciente {self.paciente.value}'
            if self.datos.tiene_particiones:
                titulo += f' · {self.split.value}'

            if self.ver.value == 'original':
                figuras = [self._figura_original(raw, margen_s, desde_s, titulo)]
            else:
                figuras = self._figuras_adaptador(raw, margen_s, desde_s, titulo)
            if self.ver_frecuencias.value and self.datos.tiene_electrodos:
                figuras.append(self._figura_frecuencias(raw, desde_s))

            imagenes = [_a_png(fig) for fig in figuras]
            clear_output(wait=True)
            if self.ver.value != 'original' and desde_s < MARGEN_FILTRO_S:
                print(f'🔴 Los primeros {MARGEN_FILTRO_S} s del fichero no llegan a la red: F02.05 los descarta porque '
                      'el filtro aún está arrancando.')
            for imagen in imagenes:
                display(imagen)

    def _recortar(self, senal, fs, margen_s):
        """Quita el margen de delante y deja justo la ventana."""
        quitar = round(margen_s * fs)
        return senal[:, quitar:quitar + round(self.ventana.value * fs)]

    def _figura_original(self, raw, margen_s, desde_s, titulo):
        """Todos los canales de EEG del fichero, a su frecuencia original (con el filtro del TFM solo si se marca)."""
        fs = raw.info['sfreq']
        senal, canales = self.datos.originales(raw)
        if self.filtro.value:
            senal = filtrar(senal, fs)
        senal = centrar(self._recortar(senal, fs, margen_s))
        estado = 'con filtro' if self.filtro.value else 'original, sin filtrar'
        return dibujar_trazado(senal, canales, fs, desde_s, self.crisis, escala_uv=self.escala.value,
                               titulo=f'{titulo} · {estado}')

    def _figuras_adaptador(self, raw, margen_s, desde_s, titulo):
        """La señal adaptada (con la original al lado, si se pide) y la log-FFT que recibe la red."""
        fs, corpus, canales = raw.info['sfreq'], self.corpus.value, self.datos.nombres_comunes
        agujas = agujas_de(corpus, self.paciente.value)
        adaptada, lfft = adaptar_ventana(self.datos.limpia(raw), corpus, margen_s, self.ventana.value, agujas)

        nombre = f'ADAPTADOR · {FS_OBJETIVO} Hz · {PASO_BANDA_HZ[0]}-{PASO_BANDA_HZ[1]} Hz + notch'
        if agujas:
            nombre += f' · sin pitido de {", ".join(f"{f:g}" for f in agujas)} Hz'
        paneles = [(nombre, adaptada, FS_OBJETIVO, COLORES_ESQUEMA['rojo'])]
        if self.ver.value == 'dos':
            original = self._recortar(self.datos.originales_comunes(raw), fs, margen_s)
            texto = f'ORIGINAL · {fs:g} Hz · sin filtrar'
            if self.filtro.value:
                original = self._recortar(filtrar(self.datos.originales_comunes(raw), fs), fs, margen_s)
                texto = f'ORIGINAL · {fs:g} Hz · con filtro'
            paneles.insert(0, (texto, original, fs, COLORES_ESQUEMA['negro']))

        modo = self.normalizacion.value
        titulo_fft = 'Lo que recibe la red (log-FFT)'
        if modo != 'ninguna':
            lfft = normalizar(lfft[None], modo)[0]
            titulo_fft += f' · normalizada por {dict((v, k) for k, v in NORMALIZACIONES_VISOR)[modo]}'
            if self.ventana.value != clip_s(corpus):
                titulo_fft += f' con esta ventana (el clip real dura {clip_s(corpus)} s)'
        return [figura_original_adaptador(paneles, canales, desde_s, self.ventana.value, self.crisis,
                                          self.escala.value, titulo),
                figura_log_fft(lfft, canales, desde_s, self.crisis, modo, titulo_fft)]

    def _figura_frecuencias(self, raw, desde_s):
        """Panel de frecuencias de la ventana: electrodos 10-20 con referencia promedio, filtrados, sin el margen."""
        electrodos = [c for c in raw.ch_names if c in POSICIONES_1020 and c not in (*ELECTRODOS_EXCLUIDOS, 'T1', 'T2')]
        fs = raw.info['sfreq']
        datos = raw.get_data(picks=electrodos) * 1e6
        datos = filtrar(datos - datos.mean(axis=0), fs)[:, round((desde_s - raw.first_samp / fs) * fs):]
        frecuencias, potencia = espectro(datos, fs)
        return figura_frecuencias(frecuencias, potencia, electrodos,
                                  f'Frecuencias de la ventana ({len(electrodos)} electrodos, referencia promedio)')

    # --- ¿Dónde se origina la crisis? ---------------------------------------------------------------------

    def _crisis_elegida(self):
        """La crisis de "Ir a crisis" o, si no hay ninguna elegida, la que más se ve en la ventana."""
        if self.ir_a_crisis.value is not None:
            return self.ir_a_crisis.value
        desde, hasta = self.inicio.value, self.inicio.value + self.ventana.value
        solape = (self.crisis.fin_s.clip(upper=hasta) - self.crisis.inicio_s.clip(lower=desde)).clip(lower=0)
        return int(solape.values.argmax()) if len(solape) and solape.max() > 0 else None

    def _mostrar_origen(self):
        """Cabeza con el aumento por electrodo (al momento) y, si se puede, el cerebro 3D con sLORETA."""
        with self.salida_origen:
            clear_output()
            indice = None if self.crisis is None else self._crisis_elegida()
            if indice is None:
                print('Elige una crisis en "Ir a crisis" o muévete hasta una (zona sombreada).')
                return
            c = self.crisis.iloc[indice]
            tramo_inicio, tramo_basal, nota = tramos_origen(self.crisis, indice, self.duracion_s)
            if tramo_basal is None:
                print(f'🔴 No se puede comparar: {nota}.')
                return
            print('Calculando...')

            # Se lee solo lo que va del primer tramo al último; los tramos pasan a segundos de lo leído
            raw = self.datos.leer(self.ruta, min(tramo_basal[0], tramo_inicio[0]), max(tramo_basal[1], tramo_inicio[1]))
            leido_desde_s = raw.first_samp / raw.info['sfreq']
            tramo_basal = recortar_inicio_plano(raw.get_data(picks='eeg') * 1e6, raw.info['sfreq'], tramo_basal,
                                                leido_desde_s)
            basal = (tramo_basal[0] - leido_desde_s, tramo_basal[1] - leido_desde_s)
            inicio = (tramo_inicio[0] - leido_desde_s, tramo_inicio[1] - leido_desde_s)
            planos = electrodos_planos(raw, basal)
            aumento = aumento_por_electrodo(raw, basal, inicio, excluir=planos)

            subtitulo = (f'Crisis {indice + 1} ({c.tipo}) · inicio {tramo_inicio[0]:.0f}-{tramo_inicio[1]:.0f} s frente a '
                         f'basal {tramo_basal[0]:.0f}-{tramo_basal[1]:.0f} s ({nota})'
                         + (f' · sin {", ".join(planos)} (planos)' if planos else ''))
            clear_output(wait=True)
            print(f'Crisis {indice + 1}: {icono_etiqueta(c.tipo)} · los electrodos que más crecen: '
                  + ', '.join(f'{e} ({v:+.1f} dB)' for e, v in aumento.head(3).items()))
            if aumento.max() <= 1:
                print('🔴 Ningún electrodo crece respecto al basal: el basal probablemente no estaba tranquilo '
                      '(otra crisis cerca, artefactos). Tómalo con cautela.')
            display(_a_png(figura_aumento_electrodos(aumento, '¿Dónde se origina la crisis?', subtitulo)))
            if HAY_3D:
                print('Calculando el cerebro 3D con sLORETA (la primera vez puede tardar un poco)...')
                self._cerebro_3d(raw, basal, inicio, planos, subtitulo)
            else:
                print('🔴 Sin pyvista no se dibuja el cerebro 3D (solo la cabeza).')

    def _cerebro_3d(self, raw, basal, inicio, planos, subtitulo):
        """El cerebro visto desde arriba con el origen estimado, con las funciones de F01.03v."""
        from tfm_comun.senal.fuentes import origen_crisis, resumen_por_region
        from tfm_comun.visual.cerebro import VISTAS, capturas_cerebro, figura_desde_arriba, limites_color
        try:
            origen = origen_crisis(raw, basal, inicio, excluir=planos, carpeta_modelos=RUTA_MODELOS_CABEZA)
            limites = limites_color(origen['cociente_db'])
            maximo, lobulos = resumen_por_region(origen['cociente_db'], origen['vertices'], origen['subjects_dir'],
                                                 limites['fmin'])
            captura = capturas_cerebro(origen, limites, vistas={'arriba': VISTAS['arriba']})['arriba']
            fig = figura_desde_arriba(origen, captura, limites, '¿Dónde se origina la crisis? Vista desde arriba',
                                      subtitulo)
        except Exception as error:   # el 3D es un extra: si falla, se dice por qué y la cabeza ya está dibujada
            print(f'🔴 No se ha podido calcular el cerebro 3D: {error}')
            return
        print(f'Origen estimado (sLORETA): {maximo["región"]} · lóbulo {maximo["lóbulo"]} · '
              f'hemisferio {maximo["hemisferio"]} · +{maximo["aumento (dB)"]:.1f} dB. '
              'Orientativo: cerebro plantilla y ~19 electrodos (precisión de lóbulo).')
        display(_a_png(fig))
        display(lobulos.head(5))


def _a_png(fig):
    """Convierte una figura en una imagen PNG a DPI_PANTALLA (pesa poco y se pinta rápido) y la cierra."""
    imagen = io.BytesIO()
    fig.savefig(imagen, format='png', dpi=DPI_PANTALLA)
    plt.close(fig)
    return Image(imagen.getvalue())
