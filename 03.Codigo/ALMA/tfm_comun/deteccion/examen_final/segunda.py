"""
Cuentas de la segunda apertura de 🟢 eval (F04.12.TUSZ rehecho, 2026-12-16) que no son las de las alarmas.

Motivo para cambiar: que cambie cómo se desglosan las cifras del examen final (por tipo, duración, episodio, montaje
o descargas dudosas).

Las alarmas y su medida son las de siempre (continuo/alarmas.py, continuo/vigilantes.py). Aquí solo:
    - la nota de un modelo o de una mezcla dentro del examen (como en F04.07 y F04.11.TUSZ), o contra 🟡 dev;
    - las ausencias seguidas como episodios (a menos de 60 s, un episodio);
    - la sensibilidad desglosada por una columna (tipo, tramo de duración...);
    - qué falsas alarmas caen en una descarga dudosa y las falsas alarmas por montaje.
"""

import numpy as np
import pandas as pd

from tfm_comun.deteccion.continuo.alarmas import HORAS_DIA, ReferenciaRangos, mezcla, segundos_por_fichero


def nota_modelo(datos, nombre):
    """La nota de un modelo (columna nota_<nombre>) o de una mezcla 'mezcla a + b' (media de rangos dentro del
    propio examen, en la escala del primero), igual que en F04.11.TUSZ."""
    if not nombre.startswith('mezcla '):
        return datos[f'nota_{nombre}'].to_numpy(float)
    a, b = nombre[len('mezcla '):].split(' + ')
    na, nb = datos[f'nota_{a}'].to_numpy(float), datos[f'nota_{b}'].to_numpy(float)
    return mezcla(na, nb, ReferenciaRangos(na), ReferenciaRangos(nb))


def rango_contra_dev(datos, dev, nombre):
    """El rango (0-1) de la nota de un modelo o mezcla medido contra las notas de 🟡 dev (escala fija; tercera apertura).

    En 🟡 dev, la mezcla y el umbral relativo se calcularon dentro de 🟡 dev (F04.07-F04.11.TUSZ). Aquí se usan esas
    mismas referencias para 🟢 eval: si se aplica a las propias notas de 🟡 dev, sale (casi) su rango propio.
    datos, dev: tablas con las columnas nota_<modelo> (las de dev, de F04.06.TUSZ, con los mismos modelos).
    """
    if not nombre.startswith('mezcla '):
        return ReferenciaRangos(dev[f'nota_{nombre}'].to_numpy(float)).rango(datos[f'nota_{nombre}'].to_numpy(float))
    a, b = nombre[len('mezcla '):].split(' + ')
    ra, rb = ReferenciaRangos(dev[f'nota_{a}'].to_numpy(float)), ReferenciaRangos(dev[f'nota_{b}'].to_numpy(float))
    m_dev = mezcla(dev[f'nota_{a}'].to_numpy(float), dev[f'nota_{b}'].to_numpy(float), ra, rb)
    m = mezcla(datos[f'nota_{a}'].to_numpy(float), datos[f'nota_{b}'].to_numpy(float), ra, rb)
    return ReferenciaRangos(m_dev).rango(m)


def tramo_duracion(duracion_s, cortes=(10, 30)):
    """El tramo de duración de cada crisis: '< 10 s', '10-30 s', '> 30 s' (con los cortes dados)."""
    etiquetas = [f'< {cortes[0]} s'] + [f'{a}-{b} s' for a, b in zip(cortes[:-1], cortes[1:])] + [f'> {cortes[-1]} s']
    return pd.Categorical(pd.cut(np.asarray(duracion_s, float), [-np.inf, *cortes, np.inf], labels=etiquetas, right=False),
                          categories=etiquetas, ordered=True)


def sensibilidad_por(crisis, por_crisis, columna):
    """Por cada valor de `columna`: crisis, detectadas, qué parte y el retraso mediano de las detectadas."""
    c = crisis.merge(por_crisis[['crisis_id', 'detectada', 'retraso_s']], on='crisis_id', how='left')
    c['detectada'] = c.detectada.fillna(False).astype(bool)
    t = c.groupby(columna, observed=True).agg(crisis=('crisis_id', 'size'), detectadas=('detectada', 'sum'),
                                              retraso_mediano_s=('retraso_s', 'median'))
    t['sensibilidad'] = t.detectadas / t.crisis
    return t[['crisis', 'detectadas', 'sensibilidad', 'retraso_mediano_s']]


def episodios(crisis, separacion_s):
    """Cada crisis con su episodio: en el mismo fichero, una crisis que empieza a menos de separacion_s del final de la
    anterior es del mismo episodio. Devuelve la tabla con la columna 'episodio'."""
    c = crisis.sort_values(['file', 'inicio_s']).reset_index(drop=True)
    if c.empty:
        return c.assign(episodio=pd.Series(dtype=str))
    fin_previo = c.groupby('file').fin_s.transform(lambda s: s.cummax().shift(1))
    nuevo = fin_previo.isna() | (c.inicio_s - fin_previo >= separacion_s)
    return c.assign(episodio=c.file.astype(str) + '_e' + np.cumsum(nuevo.to_numpy()).astype(str))


def por_episodio(crisis_con_episodio, por_crisis):
    """Una fila por episodio: paciente, crisis que tiene y si se avisó alguna."""
    c = crisis_con_episodio.merge(por_crisis[['crisis_id', 'detectada']], on='crisis_id', how='left')
    c['detectada'] = c.detectada.fillna(False).astype(bool)
    return c.groupby('episodio').agg(patient=('patient', 'first'), crisis=('crisis_id', 'size'),
                                     detectado=('detectada', 'any'))


def en_dudosa(al, dudosas):
    """Para cada alarma, si se solapa con alguna descarga dudosa (file, inicio_s, fin_s) del mismo fichero."""
    if al.empty or dudosas.empty:
        return np.zeros(len(al), bool)
    a = al[['file', 'inicio_s', 'fin_s']].reset_index(drop=True).reset_index().astype({'file': str})
    d = dudosas[['file', 'inicio_s', 'fin_s']].astype({'file': str})
    cruce = a.merge(d, on='file', suffixes=('', '_d'))
    toca = cruce[(cruce.inicio_s < cruce.fin_s_d) & (cruce.fin_s > cruce.inicio_s_d)]['index'].unique()
    return np.isin(np.arange(len(al)), toca)


def falsas_por_grupo(clips, al_marcadas, grupo_de_fichero):
    """Horas, falsas alarmas y falsas cada 24 h por grupo de ficheros (p. ej. el montaje).

    grupo_de_fichero: Serie {file: grupo}. al_marcadas: alarmas con la columna 'falsa' (de medir()).
    """
    segundos = segundos_por_fichero(clips)
    grupo = segundos.index.map(grupo_de_fichero)
    t = pd.DataFrame({'horas': segundos.groupby(grupo).sum() / 3600})
    falsas = al_marcadas[al_marcadas.falsa].file.map(grupo_de_fichero).value_counts() if len(al_marcadas) else pd.Series(dtype=int)
    t['falsas'] = falsas.reindex(t.index).fillna(0).astype(int)
    t['falsas_24h'] = t.falsas / t.horas * HORAS_DIA
    return t
