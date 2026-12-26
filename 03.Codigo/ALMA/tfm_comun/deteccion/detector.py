"""El detector definitivo en UNA sola pieza: entra un EDF y salen las crisis que detecta (F04.25.TUSZ).

Motivo para cambiar: que cambie qué piezas forman el detector definitivo o cómo se juntan sus respuestas.

Son las mismas piezas del examen final (F04.21.TUSZ), sin aprender nada nuevo. Por dentro:
    1. Cinco detectores (los de los 5 pliegues). Cada uno mezcla su red y su XGBoost, y tiene su listón.
    2. VOTAN: hay alarma mientras suenen a la vez al menos MINIMO_VOTOS de los 5.
    3. La firma de punta-onda (ausencias) vigila aparte: si salta, también es alarma.
    Dos alarmas a menos de 60 s se juntan en una.

Por qué votan: en F04.21.TUSZ la nota es la MEDIA de los 5 detectores por separado, pero una función tiene que dar una
sola respuesta. La mayoría (3 de 5) se fijó el 2026-12-24, ANTES de ver cómo salía.

Cómo se usa (no necesita los datos con los que aprendió, solo su carpeta):
    d = Detector.leer(carpeta, dispositivo)
    d.detectar(ruta_edf)      una fila por crisis detectada: inicio_s, fin_s, aviso_s, votos, quien
    d.seguir(ruta_edf)        lo mismo y, además, la línea de tiempo (una fila cada 2 s), para dibujarla
    d.responder(ruta_edf)     lo mismo en el JSON común de los tres modelos (respuesta/formulario.py): es lo que lee el sistema

La firma mira un poco hacia delante: sirve para EEG ya grabados; para un aparato en directo habría que adaptarla.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from tfm_comun.deteccion.ausencias.senal import limpiar_edf
from tfm_comun.deteccion.calma.red import N_FRECUENCIAS
from tfm_comun.deteccion.continuo.alarmas import ReferenciaRangos, alarmas
from tfm_comun.deteccion.continuo.firma import MEDIDAS, alarmas_firma, con_firma, medidas_por_segundo
from tfm_comun.deteccion.continuo.parametros import CLIP_S, DESCARTE_INICIO_S, SALTO_S
from tfm_comun.deteccion.continuo.vigilantes import unir
from tfm_comun.deteccion.examen_final.definitivo import Escala, notas_fichero
from tfm_comun.deteccion.parametros import SEMILLA_DETECCION
from tfm_comun.prediccion.modelos import xgboost_arboles
from tfm_comun.red.modelo import crear_red
from tfm_comun.respuesta.formulario import contestar, hallazgo, nota, numero
from tfm_comun.senal.remuestreo import FS_OBJETIVO

MINIMO_VOTOS = 3                      # de 5
N_CANALES = 16
CONFIGURACION = 'configuracion.json'
VERSION = 'F04.25.TUSZ'
COLUMNAS = ['file', 'inicio_s', 'fin_s', 'aviso_s', 'votos', 'quien']


def _huella(ruta):
    return hashlib.sha256(ruta.read_bytes()).hexdigest()


def suena(clips, nota, umbral, seguidos):
    """En qué clips está sonando UN detector: su nota lleva `seguidos` clips seguidos por encima del listón.
    Es la misma cuenta que continuo/alarmas.alarmas(), pero clip a clip. clips: en orden de fichero y tiempo."""
    arriba = np.asarray(nota, float) >= umbral
    fichero, desde = clips.file.to_numpy(), clips.clip_desde_s.to_numpy(float)
    nuevo = np.ones(len(clips), bool)
    nuevo[1:] = ~(arriba[:-1] & (fichero[1:] == fichero[:-1]) & np.isclose(desde[1:] - desde[:-1], SALTO_S))
    posicion = np.arange(len(clips)) - np.flatnonzero(nuevo)[np.cumsum(nuevo) - 1]
    return arriba & (posicion >= seguidos - 1)


class Detector:
    """Las piezas del detector definitivo, listas para contestar."""

    def __init__(self, redes, xgboost, escala, fondo_global, reglas, firma, normalizacion, dispositivo, minimo_votos=MINIMO_VOTOS):
        """redes: {k: {'redes', 'globales'}}. xgboost: {k: modelo}. reglas: {k: {'umbral', 'seguidos'}}.
        firma: {'nombre', 'umbral', 'seguidos', 'fusion_s'}. escala: definitivo.Escala."""
        self.redes, self.xgboost, self.escala, self.fondo_global = redes, xgboost, escala, fondo_global
        self.reglas, self.firma, self.normalizacion = reglas, firma, normalizacion
        self.dispositivo, self.minimo_votos = dispositivo, minimo_votos

    # ── Contestar ────────────────────────────────────────────────────────────────────────────────────────────────────
    def detectar(self, ruta_edf):
        """Las crisis detectadas en un EDF entero: una fila por alarma (ninguna fila = no ha detectado nada).

        inicio_s, fin_s: dónde está la crisis. aviso_s: en qué segundo habría sonado la alarma.
        votos: cuántos de los 5 detectores coincidieron, como mucho. quien: qué parte del detector avisó.
        """
        return self.seguir(ruta_edf)[0]

    def seguir(self, ruta_edf):
        """(crisis detectadas, línea de tiempo). La línea: segundo_s (cuándo se sabe), votos (0-5) y nota (0-1, la mediana)."""
        return self._seguir(*self.medir(ruta_edf))

    def _seguir(self, clips, segundos):
        notas = self.notas(clips)
        votos = self.sonando(clips, notas).sum(axis=1)
        linea = pd.DataFrame({'segundo_s': clips.clip_desde_s.to_numpy(float) + CLIP_S, 'votos': votos,
                              'nota': np.median(np.stack(list(notas.values()), axis=1), axis=1) if len(clips) else np.empty(0)})
        return self.alarmas(clips, segundos), linea

    def responder(self, ruta_edf, senal=None):
        """El JSON común: qué crisis ha detectado, con cuántos votos y por qué. senal: ver responder_con_linea()."""
        return self.responder_con_linea(ruta_edf, senal)[0]

    def responder_con_linea(self, ruta_edf, senal=None):
        """(JSON, línea de tiempo). La línea es la de seguir() con una columna más: suena (si hay votos bastantes).

        senal: los 16 canales ya limpios (256 Hz, µV), si el EDF no es de TUSZ y lo ha leído otro. Sin ella, lee el EDF.
        """
        medido = self.medir(ruta_edf) if senal is None else self.medir_senal(Path(ruta_edf).stem, senal)
        crisis, linea = self._seguir(*medido)
        linea = linea.assign(suena=linea.votos >= self.minimo_votos)
        n, minimo = len(self.reglas), self.minimo_votos
        fichas = [self._ficha(c, n) for c in crisis.itertuples(index=False)]
        maximo = int(linea.votos.max()) if len(linea) else 0
        regla = f'Como mucho suenan a la vez {maximo} de {n} detectores (hacen falta {minimo}).'
        if not fichas:
            regla += ' La firma de punta-onda tampoco salta.'
        return contestar('deteccion', VERSION, f'{len(fichas)} crisis {"detectada" if len(fichas) == 1 else "detectadas"}', regla, fichas,
                         ['El detector no ve todas las crisis: que no detecte nada no quiere decir que no haya.']), linea

    def _ficha(self, c, n):
        """Una crisis detectada, como hallazgo del JSON."""
        votan, firma = c.quien != 'punta-onda', c.quien != 'red + XGBoost'
        partes = [f'suenan {c.votos} de {n} detectores y hacen falta {self.minimo_votos}'] if votan else []
        partes += ['salta la firma de punta-onda, el ritmo típico de las ausencias'] if firma else []
        regla = ' y además '.join(partes)
        return hallazgo('crisis', 'Crisis detectada', c.inicio_s, c.fin_s,
                        nota(int(c.votos) if votan else None, self.minimo_votos, f'votos de {n} detectores'), f'{regla[0].upper()}{regla[1:]}.',
                        {'aviso_s': numero(c.aviso_s), 'votos': int(c.votos), 'quien': c.quien},
                        [] if votan else ['Sin nota: la ha encontrado la firma de punta-onda, que no vota.'])

    # ── Los pasos, por separado (para comprobarlos en el notebook) ───────────────────────────────────────────────────
    def medir(self, ruta_edf):
        """(clips con las notas de cada red y XGBoost, segundos con la firma de punta-onda) de un EDF, leído una sola vez."""
        return self.medir_senal(Path(ruta_edf).stem, limpiar_edf(ruta_edf)[0])

    def medir_senal(self, nombre, senal):
        """Lo mismo que medir(), con los 16 canales ya limpios: (16 x muestras) a 256 Hz, en µV."""
        clips = notas_fichero(senal, self.redes, self.xgboost, self.fondo_global, self.normalizacion, self.dispositivo).assign(file=nombre)
        columnas = [c for c in clips.columns if c.startswith(('red_', 'xgb_'))]
        clips[columnas] = clips[columnas].astype(float).round(5)                     # como al leerlas del CSV de F04.21.TUSZ
        desde = int(np.ceil(DESCARTE_INICIO_S))
        medidas = medidas_por_segundo(senal[:, desde * FS_OBJETIVO:])
        segundos = pd.DataFrame({'file': nombre, 'segundo_s': desde + np.arange(len(medidas['energia'])),
                                 **{m: medidas[m].astype(np.float16).astype(np.float32) for m in MEDIDAS}})      # se guardaban en float16
        return clips, segundos

    def notas(self, clips):
        """{k: la nota (0-1) del detector k en cada clip}: su red y su XGBoost a partes iguales, en la escala de los pliegues."""
        return {k: self.escala.nota(clips[f'red_{k}'].to_numpy(float), clips[f'xgb_{k}'].to_numpy(float)) for k in self.reglas}

    def sonando(self, clips, notas=None):
        """(clips, 5) True / False: qué detectores están sonando en cada clip."""
        notas = self.notas(clips) if notas is None else notas
        return np.stack([suena(clips, notas[k], r['umbral'], int(r['seguidos'])) for k, r in self.reglas.items()], axis=1)

    def alarmas_firma(self, segundos):
        """Las alarmas de la firma de punta-onda sola."""
        f = self.firma
        return alarmas_firma(segundos, con_firma(segundos, f['nombre'], f['umbral']), int(f['seguidos']), f['fusion_s'])

    def juntar(self, clips, cuantos, minimo, al_firma):
        """Las alarmas donde suenan al menos `minimo` detectores (cuantos: uno por clip), juntas con las de la firma."""
        fusion = self.firma['fusion_s']
        al = unir(alarmas(clips, np.asarray(cuantos, float), minimo, 1, fusion, CLIP_S, SALTO_S), al_firma, fusion)
        return al.astype({'inicio_s': float, 'fin_s': float, 'aviso_s': float, 'de_a': bool, 'de_b': bool})

    def alarmas(self, clips, segundos):
        """La respuesta del detector a partir de lo ya medido. Vale para uno o varios ficheros (clips en orden)."""
        votos = self.sonando(clips).sum(axis=1)
        al = self.juntar(clips, votos, self.minimo_votos, self.alarmas_firma(segundos))
        por_fichero = {f: (g.clip_desde_s.to_numpy(float), votos[g.index.to_numpy()]) for f, g in clips.reset_index(drop=True).groupby('file')}
        maximos = []
        for a in al.itertuples(index=False):
            desde, v = por_fichero.get(a.file, (np.empty(0), np.empty(0, int)))
            dentro = v[(desde < a.fin_s) & (desde + CLIP_S > a.inicio_s)]
            maximos.append(int(dentro.max()) if len(dentro) else 0)
        quien = np.select([al.de_a & al.de_b, al.de_a], ['los dos', 'red + XGBoost'], 'punta-onda') if len(al) else []
        return al.assign(votos=maximos, quien=quien)[COLUMNAS]

    # ── Guardar y leer ───────────────────────────────────────────────────────────────────────────────────────────────
    def guardar(self, carpeta, arquitectura, ajustes_xgb, origen=None):
        """Deja en `carpeta` todo lo que hace falta para usarlo, con la huella de cada fichero."""
        carpeta.mkdir(parents=True, exist_ok=True)
        for k, r in self.redes.items():
            self.xgboost[k].save_model(carpeta / f'xgboost_pliegue_{k}.json')
            torch.save({'estados': [{n: v.detach().cpu() for n, v in red.state_dict().items()} for red in r['redes']],
                        'media': torch.as_tensor(r['globales'][0]), 'desviacion': torch.as_tensor(r['globales'][1])}, carpeta / f'redes_pliegue_{k}.pt')
        np.savez_compressed(carpeta / 'escala.npz', red=self.escala.red.cuantiles, xgb=self.escala.xgb.cuantiles,
                            ordenadas=self.escala.ordenadas.astype(np.float32), fondo_global=self.fondo_global)
        ficheros = sorted(p for p in carpeta.iterdir() if p.suffix in ('.json', '.pt', '.npz') and p.name != CONFIGURACION)
        config = {'pliegues': list(self.reglas), 'reglas': {str(k): r for k, r in self.reglas.items()}, 'minimo_votos': self.minimo_votos,
                  'firma': self.firma, 'normalizacion': self.normalizacion, 'arquitectura': arquitectura, 'ajustes_xgb': ajustes_xgb,
                  'origen': origen, 'huellas': {p.name: _huella(p) for p in ficheros}}
        (carpeta / CONFIGURACION).write_text(json.dumps(config, indent=4, ensure_ascii=False, default=str), encoding='utf-8')

    @classmethod
    def leer(cls, carpeta, dispositivo='cpu'):
        carpeta = Path(carpeta)
        config = json.loads((carpeta / CONFIGURACION).read_text(encoding='utf-8'))
        for nombre, huella in config['huellas'].items():
            assert _huella(carpeta / nombre) == huella, f'{nombre} ha cambiado desde que se guardó el detector.'
        redes, xgboost = {}, {}
        for k in config['pliegues']:
            g = torch.load(carpeta / f'redes_pliegue_{k}.pt', map_location='cpu', weights_only=True)
            lista = []
            for estado in g['estados']:
                red = crear_red(N_CANALES, N_FRECUENCIAS, config['arquitectura']).to(dispositivo)
                red.load_state_dict(estado)
                lista.append(red.eval())
            redes[k] = {'redes': lista, 'globales': (g['media'].numpy(), g['desviacion'].numpy())}
            xgboost[k] = xgboost_arboles.crear(config['ajustes_xgb'], SEMILLA_DETECCION)
            xgboost[k].load_model(carpeta / f'xgboost_pliegue_{k}.json')
        with np.load(carpeta / 'escala.npz') as z:
            escala = Escala.__new__(Escala)                                          # la misma escala, sin las 2,3 millones de notas de origen
            escala.red, escala.xgb = ReferenciaRangos.desde_cuantiles(z['red']), ReferenciaRangos.desde_cuantiles(z['xgb'])
            escala.ordenadas, fondo = z['ordenadas'].astype(float), z['fondo_global']
        return cls(redes, xgboost, escala, fondo, {int(k): r for k, r in config['reglas'].items()}, config['firma'],
                   config['normalizacion'], dispositivo, config['minimo_votos'])
