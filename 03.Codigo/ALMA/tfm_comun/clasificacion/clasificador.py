"""El clasificador definitivo en UNA sola pieza: entra una crisis y sale su tipo (F05.33.TUSZ).

Motivo para cambiar: que cambie qué modelos forman el clasificador definitivo o cómo se les pregunta.

Es el mismo sistema de F05.18 (mezcla_3_realista + especialista en ausencias), sin aprender nada nuevo. Por dentro:
    1. XGBoost y las redes dicen cuánto se parece a focal, generalizada o ausencia, y se hace la media.
    2. El especialista mira el ritmo y decide si es ausencia. Si no lo es, se elige entre focal y generalizada.
    Contestan los modelos de los 5 pliegues y se hace la media, como en F05.19.
    3. Si duda entre focal y generalizada, su respuesta es "no lo sé, que lo mire el médico" (tipo_dudoso.py, F05.39.TUSZ).

Lo que devuelve de cada crisis. Quien lo use solo tiene que leerlo:
    respuesta         lo que contesta: 'CF', 'GN', 'AB' o 'dudoso'
    frase             lo mismo, para enseñarlo: 'Focal', 'No lo sé: que lo mire el médico'...
    seguridad_tipo    de 0,5 a 1, entre focal y generalizada; vacía si dice ausencia
    tipo, seguridad, prob_CF, prob_GN, prob_AB    lo que diría si tuviera que mojarse siempre: así se calculó la nota oficial

Cómo se usa (no necesita los datos con los que aprendió, solo su carpeta):
    c = Clasificador.leer(carpeta, dispositivo)
    c.clasificar_crisis(ruta_edf, segundo_en_que_empieza)      una crisis de un EDF -> {'respuesta', 'frase', 'tipo', 'seguridad', ...}
    c.clasificar_senal(clips, segundos)                        clips de 12 s ya preparados: (n, 16 canales, 3072 muestras), en µV
    c.clasificar_clips(lfft, ritmo, segundos)                  lo mismo, con las medidas ya hechas
    c.responder(ruta_edf, inicios)                             varias crisis de un EDF, en el JSON común de los tres modelos
                                                               (respuesta/formulario.py): es lo que lee el sistema
"""

import hashlib
import json
from collections import Counter

import mne
import numpy as np
import pandas as pd
import torch
from xgboost import XGBClassifier

from tfm_comun.adaptador.log_fft import log_fft_clips
from tfm_comun.adaptador.parametros import MIN_SEGUNDOS_CLIP
from tfm_comun.clasificacion import especialista_ausencias as ESP
from tfm_comun.clasificacion.examen_especialista import preguntar_a_los_5
from tfm_comun.clasificacion.modelos_pliegue import ModeloPliegue, _prob_red, _prob_xgb
from tfm_comun.clasificacion.parametros import NORMALIZACION_CLASIFICACION
from tfm_comun.clasificacion.red import RedDCRNNClasificacion
from tfm_comun.clasificacion.ritmo_ausencias import ritmo_de_clips
from tfm_comun.clasificacion.tipo_dudoso import DUDOSO, FRASE, LISTON, responder
from tfm_comun.linea_base.medidas_clip import medidas_de_clips
from tfm_comun.respuesta.formulario import con_coma, contestar, hallazgo, nota, numero
from tfm_comun.senal.remuestreo import FS_OBJETIVO

CLIP_S = 12
CONFIGURACION = 'configuracion.json'
VERSION = 'F05.33.TUSZ + F05.39.TUSZ'
SIN_CLASIFICAR = 'sin_clasificar'


def _huella(ruta):
    return hashlib.sha256(ruta.read_bytes()).hexdigest()


class Clasificador:
    """Los modelos del sistema definitivo, listos para contestar."""

    def __init__(self, modelos, especialistas, listones, peso_red, segundos_max, dispositivo):
        """modelos: {pliegue: ModeloPliegue}. especialistas: {pliegue: XGBoost}. listones: {pliegue: listón}."""
        self.modelos, self.especialistas, self.listones = modelos, especialistas, listones
        self.peso_red, self.segundos_max, self.dispositivo = peso_red, segundos_max, dispositivo
        self.clases = list(next(iter(modelos.values())).clases)

    # ── Contestar ────────────────────────────────────────────────────────────────────────────────────────────────────
    def clasificar_clips(self, lfft, ritmo, segundos):
        """Una fila por clip: lo que contesta (respuesta y frase), y el tipo y las probabilidades de los que sale."""
        lfft, segundos = np.asarray(lfft), np.asarray(segundos, float)
        medidas = medidas_de_clips(lfft, NORMALIZACION_CLASIFICACION)
        xgb = np.mean([_prob_xgb(m, medidas) for m in self.modelos.values()], axis=0)
        red = np.mean([_prob_red(m, lfft, segundos, self.dispositivo, self.segundos_max) for m in self.modelos.values()], axis=0)
        p = (1 - self.peso_red) * xgb + self.peso_red * red
        notas = pd.DataFrame(p, columns=[f'prob_{c}' for c in self.clases]).assign(pliegue=0, clase_tang='')
        notas = ESP.juntar(notas, preguntar_a_los_5(self.especialistas, self.listones, lfft, ritmo), {0: 0.5})
        columnas = [f'prob_{c}' for c in self.clases]
        return responder(pd.DataFrame({'tipo': notas.prediccion, 'seguridad': notas[columnas].max(axis=1), **{c: notas[c] for c in columnas}}))

    def clasificar_senal(self, clips, segundos=None):
        clips = np.asarray(clips)
        segundos = np.full(len(clips), float(CLIP_S)) if segundos is None else np.asarray(segundos, float)
        return self.clasificar_clips(log_fft_clips(clips, FS_OBJETIVO, segundos), ritmo_de_clips(clips), segundos)

    def clasificar_crisis(self, ruta_edf, inicio_s, corpus='tusz'):
        """El tipo de la crisis que empieza en el segundo inicio_s de un EDF: un diccionario."""
        from tfm_comun.clasificacion.crisis_flojas import _leer                    # aquí: solo hace falta si se lee un EDF
        clips, segundos = _leer(ruta_edf, [float(inicio_s)], corpus)
        return self.clasificar_senal(clips, segundos).iloc[0].to_dict()

    def responder(self, ruta_edf, inicios, leer=None):
        """El JSON común: el tipo de cada crisis, con qué seguridad y por qué. Una ficha por inicio, en el mismo orden.

        inicios: en qué segundo empieza cada crisis. Hay que dárselos: el clasificador no busca crisis.
        leer: función segundo -> (clips, segundos válidos), si el EDF no es de TUSZ y lo lee otro. Sin ella, lee el EDF.
        """
        inicios = [float(s) for s in inicios]
        fichas = []
        if inicios:
            raw = mne.io.read_raw_edf(ruta_edf, preload=False, verbose='error')
            dura = raw.n_times / raw.info['sfreq']
            for s in inicios:
                if dura - s < MIN_SEGUNDOS_CLIP:
                    c = None
                else:
                    c = self.clasificar_crisis(ruta_edf, s) if leer is None else self.clasificar_senal(*leer(s)).iloc[0].to_dict()
                fichas.append(self._ficha(c, s, min(dura, s + CLIP_S)))
        cuantas = Counter(f['respuesta'] for f in fichas)
        nombres = {'CF': 'focal', 'GN': 'generalizada', 'AB': 'ausencia', DUDOSO: '"no lo sé"', SIN_CLASIFICAR: 'sin clasificar'}
        frase = ', '.join(f'{n} {nombres[r]}' for r, n in cuantas.most_common()) or 'ninguna crisis que clasificar'
        regla = f'Entre focal y generalizada, da el tipo si su seguridad llega a {con_coma(LISTON)}. Las ausencias las decide un especialista por el ritmo.'
        return contestar('clasificacion', VERSION, frase, regla, fichas, ['El clasificador no comprueba si hay crisis: da por hecho que la hay.'])

    @staticmethod
    def _ficha(c, desde_s, hasta_s):
        """Una crisis clasificada, como hallazgo del JSON. c: lo que devuelve clasificar_crisis(), o None si queda muy poco EEG."""
        def seguridad(valor):
            return nota(valor, LISTON, 'seguridad entre focal y generalizada, de 0,5 a 1')
        if c is None:
            return hallazgo(SIN_CLASIFICAR, 'Sin clasificar: queda muy poco EEG', desde_s, hasta_s, seguridad(None),
                            f'Hacen falta al menos {MIN_SEGUNDOS_CLIP} segundos de EEG desde el inicio de la crisis.', {})
        comentarios = []
        if c['respuesta'] == 'AB':
            regla = 'El especialista en ausencias reconoce su ritmo.'
            comentarios.append('Sin nota: las ausencias no se deciden comparando focal con generalizada.')
        elif c['respuesta'] == DUDOSO:
            regla = f'Duda entre focal y generalizada: su seguridad es {con_coma(c["seguridad_tipo"])} y hace falta {con_coma(LISTON)}.'
            comentarios.append(f'Si tuviera que elegir, diría {FRASE[c["tipo"]].lower()}.')
        else:
            regla = f'Su seguridad entre focal y generalizada es {con_coma(c["seguridad_tipo"])} y hace falta {con_coma(LISTON)}.'
        detalle = {'tipo': c['tipo'], **{k: numero(c[k]) for k in ('seguridad', 'prob_CF', 'prob_GN', 'prob_AB')}}
        return hallazgo(c['respuesta'], c['frase'], desde_s, hasta_s, seguridad(numero(c['seguridad_tipo'])), regla, detalle, comentarios)

    # ── Guardar y leer ───────────────────────────────────────────────────────────────────────────────────────────────
    def guardar(self, carpeta, origen=None):
        """Deja en `carpeta` todo lo que hace falta para usarlo, con la huella de cada fichero."""
        carpeta.mkdir(parents=True, exist_ok=True)
        arquitectura = origen['arquitectura']
        for k, m in self.modelos.items():
            m.xgboost.save_model(carpeta / f'xgboost_pliegue_{k}.json')
            self.especialistas[k].save_model(carpeta / f'especialista_pliegue_{k}.json')
            torch.save({'estados': [{n: v.detach().cpu() for n, v in red.state_dict().items()} for red in m.redes],
                        'media': torch.as_tensor(m.globales[0]), 'desviacion': torch.as_tensor(m.globales[1])}, carpeta / f'redes_pliegue_{k}.pt')
        ficheros = sorted(p for p in carpeta.iterdir() if p.suffix in ('.json', '.pt') and p.name != CONFIGURACION)
        config = {'clases': self.clases, 'pliegues': list(self.modelos), 'arquitectura': arquitectura, 'peso_red': self.peso_red, 'segundos_max': self.segundos_max,
                  'listones': {str(k): v for k, v in self.listones.items()}, 'origen': origen, 'huellas': {p.name: _huella(p) for p in ficheros}}
        (carpeta / CONFIGURACION).write_text(json.dumps(config, indent=4, ensure_ascii=False, default=str), encoding='utf-8')

    @classmethod
    def leer(cls, carpeta, dispositivo='cpu'):
        config = json.loads((carpeta / CONFIGURACION).read_text(encoding='utf-8'))
        for nombre, huella in config['huellas'].items():
            assert _huella(carpeta / nombre) == huella, f'{nombre} ha cambiado desde que se guardó el clasificador.'

        def xgb(nombre):
            m = XGBClassifier()
            m.load_model(carpeta / nombre)
            return m
        modelos, especialistas = {}, {}
        for k in config['pliegues']:
            g = torch.load(carpeta / f'redes_pliegue_{k}.pt', map_location='cpu', weights_only=True)
            redes = []
            for estado in g['estados']:
                red = RedDCRNNClasificacion(**config['arquitectura']).to(dispositivo)
                red.load_state_dict(estado)
                redes.append(red.eval())
            modelos[k] = ModeloPliegue(pliegue=k, clases=config['clases'], xgboost=xgb(f'xgboost_pliegue_{k}.json'), redes=redes,
                                       globales=(g['media'].numpy(), g['desviacion'].numpy()), red_leida=True)
            especialistas[k] = xgb(f'especialista_pliegue_{k}.json')
        return cls(modelos, especialistas, {int(k): float(v) for k, v in config['listones'].items()}, config['peso_red'], config['segundos_max'], dispositivo)
