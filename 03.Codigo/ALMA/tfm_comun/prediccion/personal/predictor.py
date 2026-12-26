"""
El modelo personal de UN paciente: entra un EDF suyo y salen los avisos de "se acerca una crisis".

Motivo para cambiar: que cambie la receta de la predicción o qué se guarda de cada paciente.

Es el modelo oficial, sin cambiar nada: diez GRU pequeñas, su media, y la alarma cuando la nota llega a 0,8 (después, 30 min callada).
Solo sirve para el paciente con el que ha aprendido.

    p = Predictor.entrenar('chb01', filas, lfft, dispositivo)     aprende (filas y lfft: de preparar.py)
    p.guardar(carpeta)  ·  Predictor.leer(carpeta, dispositivo)
    p.predecir(ruta_edf)      una fila por aviso: cuándo suena y entre qué segundos se espera la crisis
    p.seguir(ruta_edf)        lo mismo y, además, la nota de cada minuto, para dibujarla
    p.responder(ruta_edf)     lo mismo en el JSON común de los tres modelos (respuesta/formulario.py): es lo que lee el sistema
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from tfm_comun.prediccion.alarmas import alarmas, en_aviso, suavizar_causal
from tfm_comun.prediccion.gru_mejor.entrenar import _entrenar_una
from tfm_comun.prediccion.gru_mejor.parametros import SEMILLAS
from tfm_comun.prediccion.personal.preparar import leer_edf_entero
from tfm_comun.prediccion.umbrales_chbmit import SOP_S, SPH_S
from tfm_comun.red.clips.en_memoria import ClipsEnMemoria
from tfm_comun.red.clips.normalizar import medias_por_paciente
from tfm_comun.red.modelo import crear_red
from tfm_comun.red.por_nino.entrenar import puntuar
from tfm_comun.red.por_nino.parametros import ARQUITECTURA, DESDE_CERO, NORMALIZACION_RED
from tfm_comun.respuesta.formulario import con_coma, contestar, hallazgo, nota, numero

VERSION = 'F03.27.CHB'
LISTON = 0.8
N_CANALES, N_FRECUENCIAS = 16, 40
MIN_CRISIS = 2                         # con menos no se entrena
CRISIS_ACONSEJABLES = 3                # con menos se entrena, pero se avisa


def huella_estudio(filas, semillas=SEMILLAS):
    """Un código que cambia si cambian los minutos de estudio o la receta."""
    texto = json.dumps([DESDE_CERO, ARQUITECTURA, NORMALIZACION_RED, list(semillas)], sort_keys=True, default=str)
    return hashlib.md5((texto + '|'.join(filas.id_clip + filas.clase)).encode()).hexdigest()[:12]


class Predictor:
    """El modelo personal de un paciente, listo para avisar."""

    def __init__(self, paciente, redes, medias, ficha, dispositivo):
        """medias: (16, 40), lo normal del paciente. ficha: lo que hay que saber del modelo (crisis, horas, agujas...)."""
        self.paciente, self.redes, self.medias, self.ficha, self.dispositivo = paciente, redes, medias, ficha, dispositivo

    # ── Aprender ─────────────────────────────────────────────────────────────────────────────────────────────────────
    @classmethod
    def entrenar(cls, paciente, filas, lfft, dispositivo, agujas_hz=(), semillas=SEMILLAS, min_crisis=MIN_CRISIS):
        """filas: un minuto por fila, con id_clip, clase ('preictal' o 'interictal'), crisis_id y segundos_validos. lfft: en el mismo orden."""
        f = filas.reset_index(drop=True).assign(patient=paciente, segundos=lambda d: d.segundos_validos, peso=1.0)
        es_pre = (f.clase == 'preictal').to_numpy()
        crisis = int(f.crisis_id[es_pre].nunique())
        assert crisis >= min_crisis, f'{paciente} tiene {crisis} crisis útiles y hacen falta {min_crisis} para entrenar su modelo.'
        assert (~es_pre).any(), f'{paciente} no tiene calma grabada lejos de las crisis.'
        _, medias = medias_por_paciente(lfft, f.patient.to_numpy())
        datos = ClipsEnMemoria(lfft, f, 'preictal', NORMALIZACION_RED, dispositivo, medias=(np.array([paciente]), medias))
        pre, calma = np.flatnonzero(es_pre), np.flatnonzero(~es_pre)
        redes = [_entrenar_una(datos, pre, calma, min(len(pre), len(calma)), s, dispositivo) for s in semillas]
        ficha = {'paciente': paciente, 'crisis': crisis, 'minutos_antes': int(es_pre.sum()), 'horas_calma': round(float((~es_pre).sum() / 60), 1),
                 'aviso': '' if crisis >= CRISIS_ACONSEJABLES else f'pocas crisis para aprender: se aconsejan {CRISIS_ACONSEJABLES} o más',
                 'liston': LISTON, 'agujas_hz': [float(a) for a in agujas_hz], 'arquitectura': ARQUITECTURA, 'huella_estudio': huella_estudio(f, semillas)}
        return cls(paciente, redes, medias[0], ficha, dispositivo)

    # ── Avisar ───────────────────────────────────────────────────────────────────────────────────────────────────────
    def puntuar(self, lfft, segundos):
        """La nota (0-1) de cada minuto: la media de las diez redes."""
        if not len(lfft):
            return np.empty(0)
        f = pd.DataFrame({'patient': self.paciente, 'clase': 'interictal', 'peso': 1.0, 'segundos': np.asarray(segundos, float)})
        datos = ClipsEnMemoria(np.asarray(lfft), f, 'preictal', NORMALIZACION_RED, self.dispositivo, medias=(np.array([self.paciente]), self.medias[None]))
        return np.stack([puntuar(red, datos, np.arange(len(f))) for red in self.redes], axis=1).mean(axis=1)

    def seguir(self, ruta_edf):
        """(avisos, línea). La línea: un minuto por fila, con inicio_s, fin_s, nota (vacía si no hay señal), suena y en_aviso."""
        filas, lfft = leer_edf_entero(ruta_edf, self.ficha['agujas_hz'])
        vale = ~filas.plano.to_numpy(bool)
        linea = pd.DataFrame({'inicio_s': filas.inicio_edf_s, 'fin_s': filas.inicio_edf_s + filas.segundos_validos, 'nota': np.nan, 'suena': False, 'en_aviso': False})
        fin, nota = linea.fin_s.to_numpy(float)[vale], self.puntuar(lfft[vale], filas.segundos_validos[vale])
        suena = alarmas(fin, suavizar_causal(fin, nota), self.ficha['liston'])
        linea.loc[vale, 'nota'], linea.loc[vale, 'suena'], linea.loc[vale, 'en_aviso'] = nota, suena, en_aviso(fin, suena)
        suenan = linea[linea.suena]
        avisos = pd.DataFrame({'aviso_s': suenan.fin_s, 'crisis_desde_s': suenan.fin_s + SPH_S, 'crisis_hasta_s': suenan.fin_s + SPH_S + SOP_S, 'nota': suenan.nota})
        return avisos.reset_index(drop=True), linea

    def predecir(self, ruta_edf):
        """Solo los avisos. Ninguna fila = no ha visto nada que avisar. Cada EDF se mira por separado."""
        return self.seguir(ruta_edf)[0]

    def responder(self, ruta_edf):
        """El JSON común: qué avisos da, con qué nota y por qué."""
        return self.responder_con_linea(ruta_edf)[0]

    def responder_con_linea(self, ruta_edf):
        """(JSON, línea). La línea es la de seguir(): un minuto por fila."""
        avisos, linea = self.seguir(ruta_edf)
        liston, antes, despues = self.ficha['liston'], SPH_S // 60, (SPH_S + SOP_S) // 60
        fichas = [hallazgo('aviso', f'Se espera una crisis entre {antes} y {despues} minutos después del aviso', a.crisis_desde_s, a.crisis_hasta_s,
                           nota(numero(a.nota), liston, 'parecido con los minutos de antes de sus crisis, de 0 a 1'),
                           f'La nota de ese minuto es {con_coma(a.nota)} y el aviso suena al llegar a {con_coma(liston)}.', {'aviso_s': numero(a.aviso_s)})
                  for a in avisos.itertuples(index=False)]
        vacios = int(linea.nota.isna().sum())
        frase = f'{len(fichas)} {"aviso" if len(fichas) == 1 else "avisos"} en {len(linea)} minutos' + (f' ({vacios} sin señal)' if vacios else '')
        if vacios == len(linea):
            regla = 'No hay ningún minuto con señal.'
        else:
            regla = f'La nota más alta es {con_coma(linea.nota.max())} y el aviso suena al llegar a {con_coma(liston)}. Después de un aviso, calla 30 minutos.'
        comentarios = [f'Este modelo solo sirve para {self.paciente}.'] + ([f'Ojo: {self.ficha["aviso"]}.'] if self.ficha.get('aviso') else [])
        return contestar('prediccion', VERSION, frase, regla, fichas, comentarios), linea

    # ── Guardar y leer ───────────────────────────────────────────────────────────────────────────────────────────────
    def guardar(self, carpeta):
        """Deja en `carpeta` las redes y la ficha del paciente."""
        carpeta = Path(carpeta)
        carpeta.mkdir(parents=True, exist_ok=True)
        torch.save({'estados': [{n: v.detach().cpu() for n, v in red.state_dict().items()} for red in self.redes], 'medias': torch.as_tensor(self.medias)}, carpeta / 'modelo.pt')
        self.ficha['huella_modelo'] = hashlib.sha256((carpeta / 'modelo.pt').read_bytes()).hexdigest()
        (carpeta / 'ficha.json').write_text(json.dumps(self.ficha, indent=4, ensure_ascii=False), encoding='utf-8')      # la ficha, al final: marca que está completo

    @classmethod
    def leer(cls, carpeta, dispositivo='cpu'):
        carpeta = Path(carpeta)
        ficha = json.loads((carpeta / 'ficha.json').read_text(encoding='utf-8'))
        assert hashlib.sha256((carpeta / 'modelo.pt').read_bytes()).hexdigest() == ficha['huella_modelo'], f'El modelo de {ficha["paciente"]} ha cambiado desde que se guardó.'
        g, redes = torch.load(carpeta / 'modelo.pt', map_location='cpu', weights_only=True), []
        for estado in g['estados']:
            red = crear_red(N_CANALES, N_FRECUENCIAS, ficha['arquitectura']).to(dispositivo)
            red.load_state_dict(estado)
            redes.append(red.eval())
        return cls(ficha['paciente'], redes, g['medias'].numpy(), ficha, dispositivo)
