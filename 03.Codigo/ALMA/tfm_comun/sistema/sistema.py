"""
El sistema: una sola función en la que entra un EDF y sale todo lo que dicen los tres modelos.

No decide nada: cada modelo devuelve su JSON (respuesta/formulario.py) y aquí solo se lee, se junta y se enseña.

Motivo para cambiar: que cambie el orden en que se pregunta a los modelos o cómo se combinan.

    s = Sistema(dispositivo)
    r = s.analizar(ruta_edf)                                      las tres piezas
    r = s.analizar(ruta_edf, predecir=False, clasificar=False)    solo la detección; con todo apagado, solo la señal
    r.respuestas    el JSON de cada pieza          r.frases    solo su frase
    r.eventos, r.ventanas    lo mismo, en tablas   r.avisos, r.carpeta

En qué segundo se clasifica: con la detección encendida, los 12 s que empiezan en inicio_s de la alarma (el "primer trozo" de
F05.17.TUSZ). Con la detección apagada, en el inicio que marcó el neurólogo, si el EDF lo trae.
"""

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from tfm_comun.clasificacion.clasificador import Clasificador
from tfm_comun.deteccion.continuo.parametros import CLIP_S
from tfm_comun.deteccion.detector import Detector
from tfm_comun.entorno.rutas import carpeta_corpus
from tfm_comun.respuesta.formulario import APAGADA, NO_CONTESTA, sin_respuesta
from tfm_comun.sistema import avisos as A
from tfm_comun.sistema import guardar, piezas
from tfm_comun.sistema.lectura import Entrada, abrir, leer_senal

CARPETAS = {
    'prediccion': carpeta_corpus(3, 'chbmit') / '27_entrenar_paciente' / 'modelos',
    'deteccion': carpeta_corpus(4, 'tusz') / '25_detector' / 'modelo',
    'clasificacion': carpeta_corpus(5, 'tusz') / '33_clasificador' / 'modelo',
}
AVISO, DETECTADA, MARCADA = 'aviso de crisis', 'crisis detectada', 'crisis marcada por el neurólogo'
COLUMNAS_EVENTOS = ['evento', 'aviso_s', 'inicio_s', 'fin_s', 'nota', 'votos', 'quien', 'respuesta_tipo', 'frase_tipo', 'seguridad_tipo',
                    'tipo', 'seguridad', 'prob_CF', 'prob_GN', 'prob_AB', 'regla', 'regla_tipo']
COLUMNAS_VENTANAS = ['pieza', 'desde_s', 'hasta_s', 'nota', 'votos', 'suena']


@dataclass
class Resultado:
    """Todo lo que sale de una ejecución."""

    entrada: Entrada
    interruptores: dict                    # {'prediccion', 'deteccion', 'clasificacion'}: encendida o no
    respuestas: dict                       # el JSON de cada pieza, tal como lo devuelve su modelo
    eventos: pd.DataFrame                  # una fila por aviso, crisis detectada o crisis marcada
    ventanas: pd.DataFrame                 # la nota de cada minuto (predicción) y de cada 2 s (detección)
    avisos: pd.DataFrame
    modelos: dict                          # qué modelo ha contestado y por qué lectura
    senal: np.ndarray = None               # los 16 canales limpios, para la figura (None si no se dibuja)
    segundos: float = 0.0                  # lo que ha tardado, sin contar la primera lectura de los modelos
    carpeta: object = None                 # dónde se ha guardado (None si no se ha guardado)

    @property
    def frases(self):
        """La frase de cada pieza."""
        return {pieza: respuesta['frase'] for pieza, respuesta in self.respuestas.items()}


def _eventos(evento, tabla):
    return tabla.assign(evento=evento).reindex(columns=COLUMNAS_EVENTOS)


def _fichas(evento, respuesta):
    """Los hallazgos de la predicción o la detección, en una tabla: una fila por ficha."""
    filas = [{'inicio_s': h['desde_s'], 'fin_s': h['hasta_s'], 'nota': h['nota']['valor'], 'regla': h['explicacion']['regla'], **h['detalle']} for h in respuesta['hallazgos']]
    tabla = pd.DataFrame(filas, columns=['inicio_s', 'fin_s', 'nota', 'regla', 'aviso_s', 'votos', 'quien'])
    return _eventos(evento, tabla.astype({'inicio_s': float, 'fin_s': float, 'aviso_s': float, 'nota': float}))


def _tipos(respuesta):
    """Los hallazgos de la clasificación, en una tabla: una fila por crisis, en el mismo orden."""
    filas = [{'respuesta_tipo': h['respuesta'], 'frase_tipo': h['frase'], 'seguridad_tipo': h['nota']['valor'], 'regla_tipo': h['explicacion']['regla'], **h['detalle']} for h in respuesta['hallazgos']]
    return pd.DataFrame(filas, columns=['respuesta_tipo', 'frase_tipo', 'seguridad_tipo', 'tipo', 'seguridad', 'prob_CF', 'prob_GN', 'prob_AB', 'regla_tipo']).astype({'seguridad_tipo': float})


class Sistema:
    """Los tres modelos juntos. Cada uno se lee de disco la primera vez que hace falta."""

    def __init__(self, dispositivo='cpu', carpetas=None):
        self.dispositivo, self.carpetas = dispositivo, {**CARPETAS, **(carpetas or {})}
        self._detector = self._clasificador = None

    @property
    def detector(self):
        if self._detector is None:
            self._detector = Detector.leer(self.carpetas['deteccion'], self.dispositivo)
        return self._detector

    @property
    def clasificador(self):
        if self._clasificador is None:
            self._clasificador = Clasificador.leer(self.carpetas['clasificacion'], self.dispositivo)
        return self._clasificador

    def analizar(self, ruta_edf, predecir=True, detectar=True, clasificar=True, paciente=None, guardar_en=None, dibujar=None, quitar_canales=()):
        """Entra un EDF y sale todo.

        predecir, detectar, clasificar: el interruptor de cada pieza. Valen todas las combinaciones.
        paciente: solo si el nombre del fichero no lo dice. guardar_en: la carpeta donde crear la de esta ejecución (None = no guarda).
        dibujar: leer la señal para la figura (None = solo si se guarda). quitar_canales: para probar qué pasa si falta un electrodo.
        """
        if detectar:
            self.detector
        if clasificar:
            self.clasificador
        empieza = time.perf_counter()
        entrada, avisos = abrir(ruta_edf, paciente, quitar_canales), A.Avisos()
        A.de_la_entrada(avisos, entrada)
        r = Resultado(entrada, {'prediccion': predecir, 'deteccion': detectar, 'clasificacion': clasificar},
                      {p: sin_respuesta(p, APAGADA, 'apagada') for p in ('prediccion', 'deteccion', 'clasificacion')}, None, None, None, {})
        dibujar = (guardar_en is not None) if dibujar is None else dibujar
        if dibujar and entrada.formato:
            r.senal = leer_senal(entrada)[0]
        eventos, ventanas = [], []

        # 1) Sin los 16 canales no se pregunta a nadie
        if not entrada.completa:
            r.respuestas.update({p: sin_respuesta(p, NO_CONTESTA, 'no contesta: faltan canales') for p, encendida in r.interruptores.items() if encendida})
            predecir = detectar = clasificar = False

        # 2) Cada pieza encendida
        if predecir:
            self._predecir(r, avisos, eventos, ventanas)
        crisis = self._detectar(r, avisos, ventanas) if detectar else None
        if clasificar:
            crisis = self._clasificar(r, avisos, crisis)
        if crisis is not None and len(crisis):
            eventos.append(crisis)

        # 3) Todo junto
        r.eventos = pd.concat(eventos, ignore_index=True).sort_values(['inicio_s', 'evento']).reset_index(drop=True) if eventos else pd.DataFrame(columns=COLUMNAS_EVENTOS)
        r.ventanas = pd.concat(ventanas, ignore_index=True) if ventanas else pd.DataFrame(columns=COLUMNAS_VENTANAS)
        r.avisos, r.segundos = avisos.tabla(), time.perf_counter() - empieza
        if guardar_en is not None:
            r.carpeta = guardar.guardar(r, guardar_en, self.dispositivo)
        return r

    # ── Las piezas, una a una ────────────────────────────────────────────────────────────────────────────────────────
    def _predecir(self, r, avisos, eventos, ventanas):
        e, carpeta = r.entrada, self.carpetas['prediccion']
        modelo, version = piezas.modelo_personal(carpeta, e, self.dispositivo)
        if modelo is None:
            r.respuestas['prediccion'] = sin_respuesta('prediccion', NO_CONTESTA, 'sin modelo personal todavía')
            avisos.poner(A.IMPIDE, A.PREDICCION, f'{e.paciente}: sin modelo personal todavía. Cada paciente necesita el suyo.')
            return
        if piezas.lectura_usada(e, piezas.CORPUS_PREDICCION) != piezas.PROPIA:
            r.respuestas['prediccion'] = sin_respuesta('prediccion', NO_CONTESTA, 'no contesta: su modelo solo lee EDF como los de CHB-MIT')
            avisos.poner(A.IMPIDE, A.PREDICCION, f'{e.paciente} tiene modelo, pero solo sabe leer EDF escritos como los de CHB-MIT.')
            return
        A.del_modelo_personal(avisos, e.paciente, piezas.receta_examinada(carpeta, e.paciente))
        r.respuestas['prediccion'], linea = piezas.predecir(modelo, e)
        r.modelos['prediccion'] = {'modelo': r.respuestas['prediccion']['version'], 'paciente': e.paciente, 'version': version, 'liston': modelo.ficha['liston'],
                                   'huella': modelo.ficha['huella_modelo'][:12], 'lectura': piezas.PROPIA}
        eventos.append(_fichas(AVISO, r.respuestas['prediccion']))
        ventanas.append(linea.rename(columns={'inicio_s': 'desde_s', 'fin_s': 'hasta_s'}).assign(pieza='prediccion').reindex(columns=COLUMNAS_VENTANAS))

    def _detectar(self, r, avisos, ventanas):
        e = r.entrada
        A.del_corpus(avisos, e, A.DETECCION)
        r.respuestas['deteccion'], linea = piezas.detectar(self.detector, e, r.senal)
        r.modelos['deteccion'] = {'modelo': r.respuestas['deteccion']['version'], 'votos necesarios': self.detector.minimo_votos, 'lectura': piezas.lectura_usada(e, piezas.CORPUS_DETECCION)}
        ventanas.append(linea.assign(pieza='deteccion', desde_s=linea.segundo_s - CLIP_S, hasta_s=linea.segundo_s).reindex(columns=COLUMNAS_VENTANAS))
        return _fichas(DETECTADA, r.respuestas['deteccion']).assign(nota=np.nan)      # sus votos van en su columna: no se mezclan con la nota de la predicción

    def _clasificar(self, r, avisos, crisis):
        """Pregunta el tipo de las crisis detectadas o, con la detección apagada, de las que marcó el neurólogo."""
        e = r.entrada
        if crisis is None:
            if e.marcas is None:
                r.respuestas['clasificacion'] = sin_respuesta('clasificacion', NO_CONTESTA, 'no contesta: no hay ninguna crisis señalada')
                avisos.poner(A.IMPIDE, A.CLASIFICACION, 'No se puede clasificar: la detección está apagada y este EDF no trae marcas del neurólogo.')
                return None
            crisis, desde = _eventos(MARCADA, e.marcas[['inicio_s', 'fin_s']]), 'el inicio que marcó el neurólogo'
        else:
            desde = 'el inicio de la alarma del detector'
            if len(crisis):
                A.del_tipo_desde_detector(avisos)
        A.del_corpus(avisos, e, A.CLASIFICACION)
        crisis = crisis.reset_index(drop=True)
        r.respuestas['clasificacion'] = piezas.clasificar(self.clasificador, e, crisis.inicio_s)
        r.modelos['clasificacion'] = {'modelo': r.respuestas['clasificacion']['version'], 'desde': desde, 'lectura': piezas.lectura_usada(e, piezas.CORPUS_CLASIFICACION)}
        tipos = _tipos(r.respuestas['clasificacion'])
        return crisis.drop(columns=tipos.columns).join(tipos)[COLUMNAS_EVENTOS]
