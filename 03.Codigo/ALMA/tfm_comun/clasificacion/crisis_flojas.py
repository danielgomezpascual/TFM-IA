"""Crisis con poca fuerza, como si el aparato las recogiera peor, y las medidas de ritmo de todos los clips (F05.18.TUSZ).

Motivo para cambiar: que cambie cómo se fabrican las crisis flojas o qué se guarda de cada clip.

Bajar el volumen de todo el clip no sería realista: el EEG normal seguiría ahí. Aquí se hace como bajar la música con gente
hablando:     crisis floja = factor × crisis + 12 s de EEG sin crisis del mismo paciente
    elegir_fondos()   de dónde sale ese EEG sin crisis: el mismo fichero, lejos de toda crisis; si no, otro del mismo paciente
    preparar()        lee los EDF una vez y guarda, para cada clip: su ritmo; una copia floja (factor al azar) para aprender;
                      y, del clip que empieza con la crisis, otra con FACTOR_EXAMEN, para examinar
"""

import numpy as np
import pandas as pd

from tfm_comun.adaptador.canales import elegir_canales
from tfm_comun.adaptador.cortes import cortar
from tfm_comun.adaptador.log_fft import log_fft_clips
from tfm_comun.adaptador.parametros import clip_s
from tfm_comun.clasificacion.parametros import CALENTAR_DESPLAZADOS_S
from tfm_comun.clasificacion.ritmo_ausencias import ritmo_de_clips
from tfm_comun.dataset.tusz.edf import leer_edf
from tfm_comun.senal.preprocesado import preprocesar_raw
from tfm_comun.senal.remuestreo import FS_OBJETIVO

FACTOR_EXAMEN, FACTORES_APRENDER, MARGENES_S, SEMILLA = 0.2, (0.2, 0.6), (30, 12), 42


def _leer(ruta_edf, desde_s, corpus):
    """Los clips de 12 s que empiezan en cada segundo del EDF: (señal (n, 16, muestras), segundos válidos)."""
    largo, desde_s = clip_s(corpus), np.asarray(desde_s, float)
    raw = leer_edf(ruta_edf, max(0.0, desde_s.min() - CALENTAR_DESPLAZADOS_S), desde_s.max() + largo + 1)
    leido_desde = raw.first_samp / raw.info['sfreq']
    comunes = elegir_canales(preprocesar_raw(raw)[0], corpus)
    desde = desde_s - leido_desde
    validos = np.minimum(largo, comunes.shape[1] / FS_OBJETIVO - desde)
    return cortar(comunes, FS_OBJETIVO, pd.DataFrame({'desde_s': desde, 'segundos_validos': validos}), largo), validos


def elegir_fondos(ficheros, crisis, duracion_de, largo=12):
    """{fichero con crisis: (fichero del fondo, segundo en que empieza)}. crisis: TODAS las anotadas (file, inicio_s, fin_s)."""
    tramos = {f: g[['inicio_s', 'fin_s']].to_numpy(float) for f, g in crisis.groupby('file')}

    def hueco(f, margen):
        x = np.arange(CALENTAR_DESPLAZADOS_S, duracion_de.get(f, 0) - largo, 2.0)
        for a, b in tramos.get(f, np.empty((0, 2))):
            x = x[(x + largo <= a - margen) | (x >= b + margen)]
        return float(x[len(x) // 2]) if len(x) else None
    ficheros, de_paciente, salida = sorted(set(ficheros)), {}, {}
    for f in sorted(duracion_de):
        de_paciente.setdefault(f[:8], []).append(f)
    for f in ficheros:
        otros = [o for o in de_paciente.get(f[:8], []) if o != f]
        for candidato, margen in [(f, MARGENES_S[0]), (f, MARGENES_S[1]), *((o, MARGENES_S[0]) for o in otros)]:
            desde = hueco(candidato, margen)
            if desde is not None:
                salida[f] = (candidato, desde)
                break
    return salida


def preparar(clips, fondos, edf_de, guardar_en, corpus='tusz', progreso=lambda x, **k: x):
    """dict de arrays en el orden de clips: 'ritmo', 'ritmo_copia', 'lfft_copia', 'factor', 'ritmo_examen', 'lfft_examen'
    (las de examen, solo en los clips con posicion_s = 0) y 'con_copia'. Se guarda; la segunda vez se lee de disco."""
    ruta = guardar_en.with_suffix('.npz')
    if ruta.exists():
        d = dict(np.load(ruta, allow_pickle=False))
        if np.array_equal(d['crisis_id'], clips.crisis_id.to_numpy(str)):
            return d
    clips = clips.reset_index(drop=True)
    n, rng = len(clips), np.random.default_rng(SEMILLA)
    d = {'crisis_id': clips.crisis_id.to_numpy(str), 'factor': rng.uniform(*FACTORES_APRENDER, n).astype(np.float32), 'con_copia': np.zeros(n, bool)}
    for k in ('ritmo', 'ritmo_copia', 'ritmo_examen'):
        d[k] = None
    for k in ('lfft_copia', 'lfft_examen', 'lfft_inicio'):
        d[k] = np.full((n, 12, 16, 40), np.nan, np.float16)
    fondo_leido = {}
    for _, g in progreso(list(clips.groupby('crisis_original', sort=False)), desc='crisis'):
        i = g.index.to_numpy()
        x, validos = _leer(edf_de[g.file.iloc[0]], g.clip_desde_edf_s, corpus)
        mezclas = {'ritmo': (i, x, validos)}
        cero = g.posicion_s.to_numpy() == 0
        d['lfft_inicio'][i[cero]] = log_fft_clips(x[cero], FS_OBJETIVO, validos[cero])
        if g.file.iloc[0] in fondos:
            origen = fondos[g.file.iloc[0]]
            if origen not in fondo_leido:
                fondo_leido = {origen: _leer(edf_de[origen[0]], [origen[1]], corpus)[0][0]}
            fondo = np.where(np.arange(x.shape[-1]) < np.round(validos[:, None, None] * FS_OBJETIVO), fondo_leido[origen], 0)
            copia, examen = x * d['factor'][i][:, None, None] + fondo, x[cero] * FACTOR_EXAMEN + fondo[cero]
            mezclas['ritmo_copia'], mezclas['ritmo_examen'] = (i, copia, validos), (i[cero], examen, validos[cero])
            d['lfft_copia'][i], d['lfft_examen'][i[cero]] = log_fft_clips(copia, FS_OBJETIVO, validos), log_fft_clips(examen, FS_OBJETIVO, validos[cero])
            d['con_copia'][i] = True
        for k, (donde, senal, _) in mezclas.items():
            m = ritmo_de_clips(senal)
            if d[k] is None:
                d[k] = np.full((n, m.shape[1]), np.nan, np.float32)
            d[k][donde] = m
    np.savez(ruta, **d)
    return d
