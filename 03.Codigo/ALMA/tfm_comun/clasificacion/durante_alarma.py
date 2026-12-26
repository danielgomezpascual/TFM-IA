"""Poner tipo a la crisis DURANTE toda la alarma, no solo con su primer trozo (F05.17.TUSZ).

Motivo para cambiar: que cambie qué trozos de la alarma se miran o cómo se juntan en una respuesta.

El fallo que arregla (F05.07, F05.08 y F05.09): a cada crisis se le ponía tipo con los primeros 12 s de su alarma. Si la alarma
empieza antes que la crisis, esos 12 s no contienen nada de ella; y si la alarma cubre varias crisis, todas reciben lo mismo.

Ahora, como haría la demo: mientras suena la alarma, un trozo de 12 s detrás de otro y un tipo para cada uno.
    trocear()     cada alarma, en trozos de 12 s seguidos (el último acaba donde acaba la alarma)
    emparejar()   qué trozos contienen cada crisis y cuántos segundos de ella
    respuestas()  una respuesta por crisis: 'primer trozo' (lo de antes) o 'durante' (media de los trozos que la contienen,
                  pesada por los segundos de crisis que lleva cada uno)
La marca del neurólogo solo sirve para corregir el examen: el modelo pone tipo a todos los trozos sin saber dónde está la crisis.
"""

import numpy as np
import pandas as pd

from tfm_comun.adaptador.canales import elegir_canales
from tfm_comun.adaptador.cortes import cortar
from tfm_comun.adaptador.log_fft import log_fft_clips
from tfm_comun.adaptador.parametros import clip_s
from tfm_comun.clasificacion.parametros import CALENTAR_DESPLAZADOS_S, CLASES_3
from tfm_comun.dataset.tusz.edf import leer_edf
from tfm_comun.senal.preprocesado import preprocesar_raw
from tfm_comun.senal.remuestreo import FS_OBJETIVO

TROZO_S = 12
PROB = [f'prob_{c}' for c in CLASES_3]
PRIMERO, DURANTE = 'primer trozo', 'durante la crisis'


def trocear(alarmas):
    """Una fila por trozo: file, alarma_s (cuándo empieza su alarma), desde_s y primero (el que se usaba antes)."""
    filas = []
    for a in alarmas.itertuples(index=False):
        enteros = np.arange(a.inicio_s, max(a.fin_s - TROZO_S, a.inicio_s) + 1e-6, TROZO_S)
        if a.fin_s - (enteros[-1] + TROZO_S) > 1e-6:
            enteros = np.r_[enteros, a.fin_s - TROZO_S]
        filas += [(a.file, float(a.inicio_s), round(float(d), 4), i == 0) for i, d in enumerate(enteros)]
    t = pd.DataFrame(filas, columns=['file', 'alarma_s', 'desde_s', 'primero'])
    return t.assign(trozo=t.file + '_' + t.desde_s.map('{:.3f}'.format))


def alarmas_de_crisis(alarmas, crisis):
    """Solo las alarmas que tocan alguna de esas crisis. crisis: con file, inicio_s y fin_s."""
    m = alarmas.reset_index(names='n').merge(crisis[['file', 'inicio_s', 'fin_s']], on='file', suffixes=('', '_c'))
    return alarmas.loc[sorted(m[(m.inicio_s < m.fin_s_c) & (m.fin_s > m.inicio_s_c)].n.unique())].reset_index(drop=True)


def emparejar(trozos, alarmas, crisis):
    """Una fila por crisis y trozo de las alarmas que la tocan, con los segundos de crisis que lleva (puede ser 0).

    'primera' = el primer trozo de la primera alarma que la toca: la respuesta de antes.
    """
    a = alarmas[['file', 'inicio_s', 'fin_s']].rename(columns={'inicio_s': 'alarma_s', 'fin_s': 'alarma_fin_s'})
    m = crisis[['crisis_id', 'file', 'inicio_s', 'fin_s']].merge(a, on='file')
    m = m[(m.alarma_s < m.fin_s) & (m.alarma_fin_s > m.inicio_s)]
    m['primera'] = m.alarma_s == m.groupby('crisis_id').alarma_s.transform('min')
    m = m.merge(trozos, on=['file', 'alarma_s'])
    m['segundos'] = (np.minimum(m.desde_s + TROZO_S, m.fin_s) - np.maximum(m.desde_s, m.inicio_s)).clip(lower=0)
    m['primera'] &= m.primero
    return m[['crisis_id', 'trozo', 'desde_s', 'inicio_s', 'segundos', 'primera']].reset_index(drop=True)


def leer_trozos(trozos, edf_de, guardar_en, corpus='tusz', progreso=lambda x, **k: x):
    """(tabla de trozos distintos con sus segundos válidos, clips (n, 12, 16, 40)). Cada alarma se lee de una vez del EDF.

    Misma cadena que los clips desplazados de F05.08. Se guardan: la segunda vez se leen de disco.
    """
    ruta, ruta_tabla = guardar_en.with_suffix('.npy'), guardar_en.with_suffix('.csv')
    unicos = trozos.sort_values(['file', 'alarma_s', 'desde_s']).drop_duplicates('trozo').reset_index(drop=True)
    if ruta.exists() and ruta_tabla.exists():
        t = pd.read_csv(ruta_tabla)
        if t.trozo.equals(unicos.trozo):
            return t, np.load(ruta)
    largo, partes, segundos = clip_s(corpus), [], []
    assert largo == TROZO_S
    for (fichero, _), g in progreso(list(unicos.groupby(['file', 'alarma_s'], sort=False)), desc=f'Leyendo {guardar_en.name}'):
        raw = leer_edf(edf_de[fichero], max(0.0, g.desde_s.min() - CALENTAR_DESPLAZADOS_S), g.desde_s.max() + largo + 1)
        leido_desde = raw.first_samp / raw.info['sfreq']
        comunes = elegir_canales(preprocesar_raw(raw)[0], corpus)
        desde = g.desde_s.to_numpy() - leido_desde
        validos = np.minimum(largo, comunes.shape[1] / FS_OBJETIVO - desde)
        partes.append(log_fft_clips(cortar(comunes, FS_OBJETIVO, pd.DataFrame({'desde_s': desde, 'segundos_validos': validos}), largo), FS_OBJETIVO, validos))
        segundos.append(validos)
    unicos['segundos_validos'] = np.concatenate(segundos)
    clips = np.concatenate(partes)
    np.save(ruta, clips)
    unicos.to_csv(ruta_tabla, index=False)
    return unicos, clips


def filas_de_trozos(trozos, parejas, crisis):
    """Los trozos como los piden los modelos: con paciente, pliegue... El tipo es el de una crisis de su alarma; no se usa."""
    de = parejas.drop_duplicates('trozo').merge(crisis[['crisis_id', 'split', 'patient', 'tipo', 'clase_tang', 'pliegue']], on='crisis_id')
    f = trozos.merge(de[['trozo', 'split', 'patient', 'tipo', 'clase_tang', 'pliegue']], on='trozo', how='left', validate='one_to_one')
    assert f.patient.notna().all(), 'Hay trozos sin crisis: sobran alarmas.'
    return f.assign(crisis_id=f.trozo, relleno=f.segundos_validos < TROZO_S)


def respuestas(notas, parejas, crisis, como):
    """Una fila por crisis vista, en el formato de siempre (prob_, prediccion, acierto). notas: las de los trozos."""
    p = parejas[parejas.primera] if como == PRIMERO else parejas[parejas.segundos > 0]
    peso = np.ones(len(p)) if como == PRIMERO else p.segundos.to_numpy()
    x = notas.set_index('crisis_id').loc[p.trozo, PROB].to_numpy(float) * peso[:, None]
    media = pd.DataFrame(x, columns=PROB).groupby(p.crisis_id.to_numpy()).sum()
    media = media.div(media.sum(axis=1), axis=0)
    r = crisis[['crisis_id', 'split', 'patient', 'tipo', 'clase_tang', 'pliegue']].merge(media, left_on='crisis_id', right_index=True)
    r = r.sort_values('crisis_id').reset_index(drop=True).assign(modelo=como)
    r['prediccion'] = np.array(CLASES_3)[r[PROB].to_numpy().argmax(axis=1)]
    return r.assign(acierto=r.prediccion == r.clase_tang)


def segundos_bien(notas, parejas, crisis):
    """De los segundos de crisis que suena la alarma, en qué parte (%) la pantalla dice el tipo correcto. Por tipo y en total."""
    p = parejas[parejas.segundos > 0].merge(crisis[['crisis_id', 'clase_tang']], on='crisis_id')
    bien = notas.set_index('crisis_id').prediccion.loc[p.trozo].to_numpy() == p.clase_tang.to_numpy()
    t = pd.DataFrame({'clase': p.clase_tang, 'segundos': p.segundos, 'bien': p.segundos * bien})
    s = t.groupby('clase')[['segundos', 'bien']].sum().reindex(CLASES_3)
    s.loc['todas'] = s.sum()
    return 100 * s.bien / s.segundos


def fuera_de_crisis(notas, parejas):
    """Qué dice la pantalla en los trozos de la alarma sin nada de crisis: cuántos son y qué parte (%) dice cada tipo."""
    con = parejas.groupby('trozo').segundos.max()
    n = notas[notas.crisis_id.isin(con.index[con == 0])]
    return {'trozos sin crisis': len(n), **{f'dice {c} (%)': 100 * float((n.prediccion == c).mean()) if len(n) else np.nan for c in CLASES_3}}


def embudo(respuesta, crisis):
    """Por tipo: crisis, vistas por el detector, bien clasificadas y de principio a fin (%)."""
    t = pd.DataFrame({'crisis': crisis.groupby('clase_tang').size(), 'vistas': respuesta.groupby('clase_tang').size(),
                      'bien': respuesta.groupby('clase_tang').acierto.sum()}).reindex(CLASES_3).fillna(0)
    t.loc['todas'] = t.sum()
    return t.assign(**{'% vistas': 100 * t.vistas / t.crisis, '% bien de las vistas': 100 * t.bien / t.vistas, '% de principio a fin': 100 * t.bien / t.crisis})
