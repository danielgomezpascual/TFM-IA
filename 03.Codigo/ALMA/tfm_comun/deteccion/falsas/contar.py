"""Contar mejor las falsas alarmas: quién las tiene, cómo le va al paciente típico y qué pone el corte en ficheros.

Motivo para cambiar: que cambie cómo se resumen las falsas alarmas de muchos pacientes.

En sencillo: si en un edificio de 100 vecinos uno pone la música a tope, la media de ruido sube para todos, pero el
vecino típico vive tranquilo. Hay que dar las dos cifras.
"""

import numpy as np
import pandas as pd

from tfm_comun.deteccion.continuo.alarmas import medir, por_paciente, segundos_por_fichero
from tfm_comun.deteccion.continuo.dos_marcas import tiempo_sonando
from tfm_comun.deteccion.continuo.medir_bien import aviso_propio, azar, equilibrada
from tfm_comun.deteccion.continuo.medir_bien import por_paciente as media_por_paciente
from tfm_comun.deteccion.continuo.parametros import GRUPOS_EQUILIBRIO, HORAS_DIA, TIPO_AUSENCIAS
from tfm_comun.deteccion.falsas import parametros as P

COLUMNAS_ALARMA = ['file', 'inicio_s', 'fin_s', 'aviso_s', 'de_a', 'de_b']


def examinar_alarmas(examen, al, veces_azar=0):
    """Las cifras de unas alarmas ya hechas (las mismas cuentas que examen_turnos.examinar, más el retraso).

    examen: preparar_examen(). al: COLUMNAS_ALARMA. Devuelve {'cifras', 'propio', 'alarmas', 'por_crisis'}.
    """
    cr, ep = examen['crisis'], examen['episodios']
    cifras, por_crisis, al = medir(al[COLUMNAS_ALARMA], cr, examen['horas'])
    propio = aviso_propio(al, ep)
    grupos, media_grupos = equilibrada(propio, ep)
    media, con_aviso, _ = media_por_paciente(propio, ep)
    absz = (cr.tipo == TIPO_AUSENCIAS).to_numpy()
    salida = {'episodios (%)': 100 * propio.mean(), **{f'{g} (%)': 100 * grupos[g] for g in GRUPOS_EQUILIBRIO},
              'equilibrada (%)': 100 * media_grupos, 'media por paciente (%)': 100 * media, 'pacientes con aviso': con_aviso,
              'ausencias tocadas': int(por_crisis.detectada.to_numpy(bool)[absz].sum()), 'falsas / 24 h': cifras['falsas_24h'],
              'retraso mediano (s)': cifras['retraso_mediano_s'], 'tiempo sonando (%)': 100 * tiempo_sonando(al, cr, examen['horas'])}
    if veces_azar:
        salida['azar (%)'] = 100 * azar(al, ep, examen['limites'], veces_azar)
    return {'cifras': salida, 'propio': propio, 'alarmas': al, 'por_crisis': por_crisis}


def tabla_pacientes(clips, resultado, examen):
    """Una fila por paciente, de más a menos falsas: horas, crisis, detectadas, falsas y falsas_24h."""
    t = por_paciente(clips, resultado['alarmas'], examen['crisis'], resultado['por_crisis'])
    return t.sort_values(['falsas', 'falsas_24h'], ascending=False)


def concentracion(pacientes, peores=P.PEORES):
    """Cuánto se concentran: {parte de los peores, cuántos pacientes hacen la mitad, cuántos no tienen ninguna...}."""
    f = np.sort(pacientes.falsas.to_numpy())[::-1]
    acumulada = np.cumsum(f) / max(f.sum(), 1)
    return {'falsas': int(f.sum()), 'pacientes': len(f), f'de los {peores} peores (%)': 100 * float(acumulada[peores - 1]),
            'pacientes que hacen la mitad': int(np.searchsorted(acumulada, 0.5) + 1),
            'pacientes sin ninguna falsa (%)': 100 * float((f == 0).mean())}


def paciente_tipico(pacientes, horas_minimas=P.HORAS_MINIMAS, tope=12):
    """La cifra de siempre (todo junto) al lado de cómo le va a cada paciente con bastante EEG."""
    t = pacientes[pacientes.horas >= horas_minimas]
    q = t.falsas_24h.quantile([0.5, 0.75, 0.9])
    return {'todo junto, todos': pacientes.falsas.sum() / pacientes.horas.sum() * HORAS_DIA,
            f'pacientes con ≥ {horas_minimas:g} h': len(t), 'todo junto, esos': t.falsas.sum() / t.horas.sum() * HORAS_DIA,
            'paciente típico (mediana)': float(q[0.5]), '3 de cada 4 tienen menos de': float(q[0.75]),
            '9 de cada 10 tienen menos de': float(q[0.9]), f'pacientes con ≤ {tope} (%)': 100 * float((t.falsas_24h <= tope).mean())}


def sin_primer_minuto(clips, resultado, examen, hasta_s=P.MINUTO_INICIAL_S):
    """Las mismas cuentas con y sin el primer minuto de cada fichero. Se quitan sus falsas, sus horas Y sus episodios."""
    segundos = segundos_por_fichero(clips)
    desde = clips.groupby('file').clip_desde_s.min()
    quitados = np.minimum((hasta_s - desde).clip(lower=0), segundos)
    al, ep, propio = resultado['alarmas'], examen['episodios'], resultado['propio']
    falsas, dentro = al[al.falsa], (ep.inicio_s < hasta_s).to_numpy()
    horas, horas_q = segundos.sum() / 3600, quitados.sum() / 3600
    n, n_q = len(falsas), int((falsas.inicio_s < hasta_s).sum())
    fila = lambda f, h, e: {'horas': h, 'falsas': f, 'falsas / 24 h': f / h * HORAS_DIA, 'episodios': int(e.sum()), 'avisados (%)': 100 * propio[e].mean()}
    return pd.DataFrame({'todo el EEG': fila(n, horas, np.ones(len(ep), bool)), 'solo el primer minuto': fila(n_q, horas_q, dentro),
                         'sin el primer minuto': fila(n - n_q, horas - horas_q, ~dentro)}).T
