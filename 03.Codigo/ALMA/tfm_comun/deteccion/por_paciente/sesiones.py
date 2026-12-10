"""
Qué pacientes sirven, en qué orden van sus sesiones y qué aprende el detector antes de cada sesión de examen.

Motivo para cambiar: que cambie qué cuenta como sesión de examen o con qué sesiones se afina para cada una.

En sencillo: las sesiones de un paciente de TUSZ (s001, s002...) van en orden de tiempo. Para cada sesión se decide:
    - si se EXAMINA con detector propio (si antes ya tuvo alguna crisis que aprender), y
    - con qué sesiones se afina ese detector (su "versión").
Dos formas ('modo'):
    'pasado'      -> solo con las sesiones ANTERIORES, como la app de verdad. El detector se vuelve a afinar cada vez
                     que hay una crisis nueva confirmada: todas las sesiones hasta la siguiente crisis usan la misma
                     versión (hasta la última sesión con crisis).
    'dejar_fuera' -> con TODAS las demás sesiones del paciente (también las de después). Cada sesión, su versión.
                     Es el examen habitual de 🧒 CHB-MIT ("dejar fuera una crisis"); aquí, extra.
Las sesiones de examen son las MISMAS en los dos modos (las de 'pasado'), para poder comparar.
"""

import pandas as pd

from tfm_comun.deteccion.por_paciente.parametros import MIN_CRISIS_PASADO

MODOS = ('pasado', 'dejar_fuera')


def sesiones_de(clips, crisis):
    """Una fila por (paciente, sesión), en orden de tiempo: horas, ficheros y crisis.

    Parámetros:
        clips: los clips en continuo (patient, session, file, segundos_validos). crisis: (patient, file, crisis_id).
    """
    s = clips.groupby(['patient', 'session']).agg(horas=('segundos_validos', lambda x: x.sum() / 3600),
                                                  ficheros=('file', 'nunique')).reset_index()
    sesion_de_fichero = clips.drop_duplicates('file').set_index('file').session
    c = crisis.assign(session=crisis.file.map(sesion_de_fichero)).groupby(['patient', 'session']).size()
    s['crisis'] = [int(c.get((p, x), 0)) for p, x in zip(s.patient, s.session)]
    return s.sort_values(['patient', 'session']).reset_index(drop=True)


def planes_paciente(sesiones_paciente, modo='pasado', min_crisis=MIN_CRISIS_PASADO):
    """Las sesiones de examen de un paciente y qué aprende cada una.

    Parámetros:
        sesiones_paciente: las filas de sesiones_de() de UN paciente (en orden).
    Devuelve: DataFrame (patient, session, version, aprende, crisis_aprendidas), una fila por sesión de examen.
        aprende: tupla de sesiones con las que se afina. version: nombre corto de esa tupla (las sesiones que la
        comparten usan el mismo detector).
    """
    assert modo in MODOS, f'modo {modo!r} desconocido: usa uno de {MODOS}'
    s = sesiones_paciente.reset_index(drop=True)
    nombres, crisis = s.session.tolist(), s.crisis.tolist()
    filas = []
    for k in range(len(s)):
        antes = sum(crisis[:k])
        if antes < min_crisis:
            continue                                     # aún no hay nada que aprender: detector general
        if modo == 'pasado':
            ultima = max(j for j in range(k) if crisis[j] > 0)
            aprende = tuple(nombres[:ultima + 1])        # hasta la última sesión con crisis antes de esta
        else:
            aprende = tuple(n for j, n in enumerate(nombres) if j != k)
        filas.append({'patient': s.patient.iloc[0], 'session': nombres[k], 'aprende': aprende,
                      'crisis_aprendidas': int(sum(c for n, c in zip(nombres, crisis) if n in aprende)),
                      'crisis_examen': int(crisis[k])})
    p = pd.DataFrame(filas, columns=['patient', 'session', 'aprende', 'crisis_aprendidas', 'crisis_examen'])
    p['version'] = [f'{a[0]}-{a[-1]}' if modo == 'pasado' else f'sin_{x}' for a, x in zip(p.aprende, p.session)]
    return p


def planes(sesiones, modo='pasado', pacientes=None, min_crisis=MIN_CRISIS_PASADO):
    """planes_paciente() de todos los pacientes (o de `pacientes`), juntos."""
    partes = [planes_paciente(g, modo, min_crisis) for p, g in sesiones.groupby('patient', sort=True)
              if pacientes is None or p in set(pacientes)]
    partes = [p for p in partes if len(p)]
    return pd.concat(partes, ignore_index=True) if partes else planes_paciente(sesiones.iloc[:0], modo, min_crisis)


def pacientes_aptos(sesiones, min_crisis=MIN_CRISIS_PASADO):
    """Una fila por paciente con lo necesario para decidir si entra, y la columna 'apto'.

    Entra si tiene alguna sesión de examen (con algo aprendido antes) que tenga al menos una crisis: si no, no se puede
    medir si su detector propio detecta mejor.
    """
    p = planes(sesiones, 'pasado', min_crisis=min_crisis)
    t = sesiones.groupby('patient').agg(sesiones=('session', 'size'), horas=('horas', 'sum'), crisis=('crisis', 'sum'),
                                        sesiones_con_crisis=('crisis', lambda c: int((c > 0).sum())))
    e = p.groupby('patient').agg(sesiones_examen=('session', 'size'), crisis_examen=('crisis_examen', 'sum'),
                                 versiones=('version', 'nunique'))
    t = t.join(e).fillna({'sesiones_examen': 0, 'crisis_examen': 0, 'versiones': 0})
    t[['sesiones_examen', 'crisis_examen', 'versiones']] = t[['sesiones_examen', 'crisis_examen', 'versiones']].astype(int)
    t['apto'] = t.crisis_examen > 0
    return t.sort_values(['apto', 'crisis'], ascending=False)
