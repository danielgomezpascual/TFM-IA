"""Apto / no apto: mirar el principio del EEG de cada paciente y decidir si el detector es de fiar con él.

Motivo para cambiar: que cambie cómo se decide si un paciente es apto o cómo se juzga esa decisión.

En sencillo, como probarse unas gafas antes de comprarlas: si en la primera hora suena sin parar, se avisa de que con
esa persona el detector no es fiable. Hay dos formas:
    'nadie revisa'  cuentan TODOS los avisos del principio. Un paciente con muchas crisis de verdad también cae: es su pega.
    'alguien revisa la primera hora'  cuentan solo los avisos falsos.
Siempre se juzga con lo que viene DESPUÉS, en todos los pacientes por igual. Quitar pacientes al azar no bajaría las
falsas por 24 h: si bajan, es que el principio anuncia de verdad lo que viene.
"""

import numpy as np
import pandas as pd

from tfm_comun.deteccion.continuo.alarmas import segundos_por_fichero
from tfm_comun.deteccion.continuo.parametros import HORAS_DIA
from tfm_comun.deteccion.falsas import parametros as P

FORMAS = {'nadie revisa': False, 'alguien revisa la primera parte': True}


def reloj(clips):
    """Para cada fichero, cuánto EEG de ese paciente había ya antes (files en orden): DataFrame con antes_s, desde_s y patient."""
    t = pd.DataFrame({'segundos': segundos_por_fichero(clips), 'desde_s': clips.groupby('file').clip_desde_s.min(),
                      'patient': clips.groupby('file').patient.first()}).sort_index()
    t['antes_s'] = t.groupby('patient').segundos.cumsum() - t.segundos
    return t


def momento(tabla, hora):
    """En qué segundo del EEG acumulado del paciente empieza cada fila (file, inicio_s)."""
    return (tabla.file.map(hora.antes_s) + tabla.inicio_s - tabla.file.map(hora.desde_s)).to_numpy(float)


def observar(hora, al, episodios, propio, observar_min, max_avisos, solo_falsas):
    """Una fila por paciente con tiempo suficiente: si es apto y qué pasa DESPUÉS de observarlo."""
    s = 60 * observar_min
    total = hora.groupby('patient').segundos.sum()
    t = pd.DataFrame({'horas': (total - s) / 3600})[total >= s + 60 * P.MINIMO_DESPUES_MIN]
    cuenta = lambda pacientes: pacientes.value_counts().reindex(t.index).fillna(0).astype(int)
    t_al, t_ep = momento(al, hora), momento(episodios, hora)
    de_al, falsa = al.file.map(hora.patient), al.falsa.to_numpy(bool)
    t['avisos al principio'] = cuenta(de_al[(t_al < s) & (falsa if solo_falsas else True)])
    t['falsas'] = cuenta(de_al[(t_al >= s) & falsa])
    t['episodios'] = cuenta(episodios.patient[t_ep >= s])
    t['avisados'] = cuenta(episodios.patient[(t_ep >= s) & np.asarray(propio, bool)])
    t['apto'] = t['avisos al principio'] < max_avisos
    return t


def _resumen(t):
    con = t[t.episodios > 0]
    return {'pacientes': len(t), 'horas': t.horas.sum(), 'falsas / 24 h': t.falsas.sum() / t.horas.sum() * HORAS_DIA if len(t) else np.nan,
            'episodios': int(t.episodios.sum()), 'avisados (%)': 100 * t.avisados.sum() / t.episodios.sum() if t.episodios.sum() else np.nan,
            'media por paciente (%)': 100 * float((con.avisados / con.episodios).mean()) if len(con) else np.nan}


def comparar(t, veces=2000, semilla=P.SEMILLA):
    """(tabla todos / aptos / no aptos, juicio): el juicio lleva el cambio con su intervalo (se sortean pacientes)."""
    tabla = pd.DataFrame({'todos': _resumen(t), 'aptos': _resumen(t[t.apto]), 'no aptos': _resumen(t[~t.apto])}).T
    rng, v = np.random.default_rng(semilla), t[['falsas', 'horas']].to_numpy(float)
    apto, cambios = t.apto.to_numpy(bool), []
    for _ in range(veces):
        i = rng.integers(0, len(t), len(t))
        todos, aptos = v[i].sum(0), v[i][apto[i]].sum(0)
        if todos[0] > 0 and aptos[1] > 0:
            cambios.append((aptos[0] / aptos[1]) / (todos[0] / todos[1]) - 1)
    juicio = {'cambio': tabla.loc['aptos', 'falsas / 24 h'] / tabla.loc['todos', 'falsas / 24 h'] - 1,
              'desde': float(np.quantile(cambios, .025)), 'hasta': float(np.quantile(cambios, .975)), 'no aptos': float((~t.apto).mean()),
              'episodios fuera': float(t.episodios[~t.apto].sum() / max(t.episodios.sum(), 1))}
    return tabla, juicio
