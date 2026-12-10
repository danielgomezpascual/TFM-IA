"""
Probar todas las reglas de alarma, elegir la de cada paciente con los OTROS 11 ("dejar fuera uno") y comparar.

Motivo para cambiar: que cambie cómo se elige la regla de alarma o cómo se juntan las cifras de los pacientes.

En sencillo, como un examen en el que nadie corrige el suyo:
    1. rejilla(): cada regla (umbral, clips seguidos, fusión) se aplica a todos los ficheros y se guardan las cuentas de
       CADA paciente (y qué ausencias avisa).
    2. por_pliegues(): para cada paciente, se suman las cuentas de los otros 11 y se elige la regla que más ausencias
       avisa sin pasar de X falsas alarmas al día. Esa regla se aplica a él. Así la cifra no está inflada por haber
       elegido la regla mirando al propio paciente.
    3. curva(): con TODOS los pacientes a la vez, lo mejor que se puede conseguir con cada número de falsas alarmas
       (optimista: solo para dibujar).
"""

import numpy as np
import pandas as pd

from tfm_comun.deteccion.ausencias.continuo.alarmas_rama import union
from tfm_comun.deteccion.ausencias.continuo.cuentas import cuentas, falsas_de
from tfm_comun.deteccion.continuo.parametros import HORAS_DIA

CLAVE = ['umbral', 'seguidos', 'fusion_s']
GENERAL = 'regla_general'               # en la unión: la regla del detector general que acompaña (p. ej. 'u0.6·s1·f60')


def claves(tabla):
    """Las columnas que forman una regla: CLAVE y, en la unión, también la regla del general."""
    # Ojo: en un CSV con varios detectores la columna existe también en los que no son unión (vacía): no cuenta.
    return ([GENERAL] if GENERAL in tabla and tabla[GENERAL].notna().any() else []) + CLAVE


def rejilla(generar, crisis, objetivo, descargas, horas, paciente_de, umbrales, seguidos, fusiones, progreso=None,
            general=None, todas=False):
    """Todas las reglas de la rejilla.

    Parámetros:
        generar: función (umbral, seguidos, fusion_s) -> alarmas. El resto, como cuentas.cuentas().
        general: en la unión, el nombre de la regla del detector general que acompaña (columna GENERAL).
        todas: si True, por_crisis lleva TODAS las crisis (con 'es_objetivo'), no solo las ausencias (F03.18.TUSZ).
    Devuelve: (pacientes, por_crisis): una fila por regla y paciente con sus cuentas, y una fila por regla y ausencia
        (o por regla y crisis, con todas=True): crisis_id, patient, detectada, retraso_s.
    """
    objetivo = set(objetivo)
    reglas = [(u, s, f) for u in umbrales for s in seguidos for f in fusiones]
    partes_p, partes_c = [], []
    for u, s, f in (reglas if progreso is None else progreso(reglas, leave=False)):
        t, pc = cuentas(generar(u, s, f), crisis, objetivo, descargas, horas, paciente_de)
        extra = {} if general is None else {GENERAL: general}
        partes_p.append(t.reset_index().assign(umbral=u, seguidos=s, fusion_s=f, **extra))
        pc = pc.assign(es_objetivo=pc.crisis_id.isin(objetivo)) if todas else pc[pc.crisis_id.isin(objetivo)]
        partes_c.append(pc.assign(umbral=u, seguidos=s, fusion_s=f, **extra))
    return pd.concat(partes_p, ignore_index=True), pd.concat(partes_c, ignore_index=True)


def nombre_regla(umbral, seguidos, fusion_s):
    """Nombre corto de una regla del general, p. ej. 'u0.6·s1·f60'."""
    return f'u{umbral:g}·s{int(seguidos)}·f{int(fusion_s)}'


def rejilla_union(generar_rama, alarmas_general, crisis, objetivo, descargas, horas, paciente_de, umbrales, seguidos,
                  fusiones, progreso=None, todas=False):
    """La rejilla de la UNIÓN: cada regla del de ausencias con cada regla del general (alarmas_general: {nombre: alarmas}).

    Devuelve lo mismo que rejilla(), con la columna GENERAL (qué regla del general acompaña).
    """
    partes_p, partes_c = [], []
    nombres = list(alarmas_general)
    for nombre in (nombres if progreso is None else progreso(nombres, desc='Reglas del general')):
        al_g = alarmas_general[nombre]
        p, c = rejilla(lambda u, s, f, g=al_g: union(g, generar_rama(u, s, f)), crisis, objetivo, descargas, horas,
                       paciente_de, umbrales, seguidos, fusiones, general=nombre, todas=todas)
        partes_p.append(p)
        partes_c.append(c)
    return pd.concat(partes_p, ignore_index=True), pd.concat(partes_c, ignore_index=True)


def sumar(pacientes, quienes, variante):
    """Las cifras de cada regla sumando solo los pacientes `quienes`: ausencias, avisadas, falsas y falsas_24h."""
    t = pacientes[pacientes.patient.isin(quienes)].assign(falsas_v=lambda d: falsas_de(d, variante))
    s = t.groupby(claves(t), sort=False)[['horas', 'ausencias', 'avisadas', 'otras', 'otras_avisadas', 'falsas_v',
                                      'segundos_alarma']].sum()
    s = s.rename(columns={'falsas_v': 'falsas'})
    s['falsas_24h'] = s.falsas / s.horas * HORAS_DIA
    s['% avisadas'] = 100 * s.avisadas / s.ausencias.where(s.ausencias > 0)
    s['crisis_avisadas'] = s.avisadas + s.otras_avisadas          # todas las crisis (ausencias + otras)
    s['% tiempo en alarma'] = 100 * s.segundos_alarma / (s.horas * 3600)
    return s.reset_index()


OBJETIVOS = {'ausencias': ['avisadas'], 'todas': ['crisis_avisadas', 'avisadas']}


def elegir(totales, limite, objetivo='ausencias'):
    """La regla con como mucho `limite` falsas alarmas al día que más avisa (fila) o None.

    objetivo: 'ausencias' (más ausencias, F03.16-F03.17.TUSZ) o 'todas' (más crisis de cualquier tipo; empate -> más
    ausencias; F03.18.TUSZ). Después: menos falsas alarmas -> menos clips seguidos -> menos fusión -> umbral más alto.
    """
    t = totales[totales.falsas_24h <= limite + 1e-9]
    if t.empty:
        return None
    orden = OBJETIVOS[objetivo]
    return t.sort_values([*orden, 'falsas_24h', 'seguidos', 'fusion_s', 'umbral'],
                         ascending=[False] * len(orden) + [True, True, True, False], kind='stable').iloc[0]


def por_pliegues(pacientes, por_crisis, limite, variante, grupos=None, objetivo='ausencias'):
    """La cifra honesta: la regla de cada paciente se elige con los otros y se cuenta en él.

    grupos: {paciente: grupo}. Por defecto cada paciente es su propio grupo ("dejar fuera uno"); con grupos (p. ej. los 5
    grupos de pacientes de F03.08.TUSZ) se deja fuera el grupo entero. objetivo: como en elegir().

    Si ninguna regla cumple el límite con los otros 11, ese paciente se queda SIN alarmas (el detector estaría apagado):
    cuenta 0 ausencias avisadas y 0 falsas alarmas, y se marca en la columna 'sin_regla' para que se vea.

    Devuelve: (por_paciente, ausencias): una fila por paciente (su regla y sus cuentas) y una fila por ausencia
        (crisis_id, patient, detectada, retraso_s) con la regla de su paciente.
    """
    todos = sorted(pacientes.patient.unique())
    grupo = {p: p for p in todos} if grupos is None else {p: grupos[p] for p in todos}
    clave = claves(pacientes)
    elegida = {}
    for g in sorted(set(grupo.values()), key=str):
        elegida[g] = elegir(sumar(pacientes, [q for q in todos if grupo[q] != g], variante), limite, objetivo)
    filas, partes = [], []
    de_regla = {}                           # lo de cada grupo con su regla, buscado una sola vez (la rejilla es grande)
    for g, fila in elegida.items():
        if fila is not None:
            regla = {k: fila[k] for k in clave}
            mp = (pacientes[clave] == pd.Series(regla)).all(axis=1)
            mc = (por_crisis[clave] == pd.Series(regla)).all(axis=1)
            de_regla[g] = (regla, pacientes[mp], por_crisis[mc])
    for p in todos:
        fila = elegida[grupo[p]]
        if fila is None:                      # ninguna regla cumple: ese paciente no tendría alarmas
            regla = {k: np.nan for k in clave}
            propio = pacientes[pacientes.patient.eq(p)].iloc[:1].assign(avisadas=0, otras_avisadas=0, falsas=0, dudosas=0,
                                                                         segundos_alarma=0.0)
            aus = por_crisis[por_crisis.patient.eq(p)].drop_duplicates('crisis_id').assign(detectada=False, retraso_s=np.nan)
        else:
            regla, pg, cg = de_regla[grupo[p]]
            propio = pg[pg.patient.eq(p)]
            aus = cg[cg.patient.eq(p)]
        r = propio.iloc[0]
        filas.append({'patient': p, **regla, 'horas': r.horas, 'ausencias': int(r.ausencias),
                      'avisadas': int(r.avisadas), 'otras': int(r.otras), 'otras_avisadas': int(r.otras_avisadas),
                      'falsas': int(falsas_de(r, variante)), 'dudosas': int(r.dudosas),
                      'segundos_alarma': float(r.segundos_alarma), 'sin_regla': fila is None})
        partes.append(aus[['crisis_id', 'patient', 'detectada', 'retraso_s', *(['es_objetivo'] if 'es_objetivo' in aus else [])]])
    return pd.DataFrame(filas).set_index('patient'), pd.concat(partes, ignore_index=True).set_index('crisis_id')


def totales(por_paciente):
    """Las cifras sumadas de una tabla por paciente (de por_pliegues o de una regla fija)."""
    t = por_paciente[['horas', 'ausencias', 'avisadas', 'otras', 'otras_avisadas', 'falsas', 'segundos_alarma']].sum()
    return {'ausencias': int(t.ausencias), 'avisadas': int(t.avisadas),
            '% avisadas': 100 * t.avisadas / t.ausencias if t.ausencias else np.nan,
            'otras': int(t.otras), 'otras_avisadas': int(t.otras_avisadas), 'falsas': int(t.falsas),
            'horas': float(t.horas), 'falsas_24h': t.falsas / t.horas * HORAS_DIA if t.horas else np.nan,
            '% tiempo en alarma': 100 * t.segundos_alarma / (t.horas * 3600) if t.horas else np.nan,
            'pacientes sin regla': int(por_paciente['sin_regla'].sum()) if 'sin_regla' in por_paciente else 0}


def regla_elegida(pacientes, limite, variante, objetivo='ausencias'):
    """La regla elegida con TODOS los pacientes (la que se llevaría a 🟢 eval): dict o None."""
    fila = elegir(sumar(pacientes, pacientes.patient.unique(), variante), limite, objetivo)
    return None if fila is None else {k: fila[k] for k in claves(pacientes)}


def regla_fija(pacientes, por_crisis, regla, variante):
    """Como por_pliegues, pero con la MISMA regla para todos (p. ej. la oficial de F03.08.TUSZ)."""
    clave = list(regla)
    m = (pacientes[clave] == pd.Series(regla)).all(axis=1)
    assert m.any(), f'La regla {regla} no está en la rejilla.'
    t = pacientes[m].set_index('patient')
    pp = t[['horas', 'ausencias', 'avisadas', 'otras', 'otras_avisadas', 'segundos_alarma']].assign(
        falsas=falsas_de(t, variante).astype(int), dudosas=t.dudosas, **regla)
    mc = (por_crisis[clave] == pd.Series(regla)).all(axis=1)
    cols = ['patient', 'detectada', 'retraso_s', *(['es_objetivo'] if 'es_objetivo' in por_crisis else [])]
    return pp, por_crisis[mc].set_index('crisis_id')[cols]


def curva(pacientes, variante, objetivo='ausencias'):
    """Con todos los pacientes a la vez: para cada número de falsas alarmas, lo máximo que se avisa (la "frontera").

    objetivo: 'ausencias' (ausencias avisadas) o 'todas' (crisis avisadas de cualquier tipo).
    Optimista (la regla se elige mirando a todos): solo para dibujar cómo de buena es la curva de cada detector.
    """
    col = OBJETIVOS[objetivo][0]
    t = sumar(pacientes, pacientes.patient.unique(), variante).sort_values(['falsas_24h', col],
                                                                           ascending=[True, False])
    mejor, filas = -1, []
    for i, fila in t.iterrows():
        if fila[col] > mejor:
            filas.append(i)
            mejor = fila[col]
    return t.loc[filas].reset_index(drop=True)


def intervalo_pacientes(por_paciente, veces=1000, nivel=0.95, semilla=42, objetivo='ausencias'):
    """Intervalo de confianza del % avisado y de las falsas alarmas al día, sorteando PACIENTES.

    objetivo: 'ausencias' (% de ausencias avisadas) o 'todas' (% de crisis avisadas, de cualquier tipo).
    """
    rng = np.random.default_rng(semilla)
    p = por_paciente
    if objetivo == 'todas':
        p = p.assign(ausencias=p.ausencias + p.otras, avisadas=p.avisadas + p.otras_avisadas)
    t = p[['horas', 'ausencias', 'avisadas', 'falsas']].to_numpy(float)
    pct, fa = [], []
    for _ in range(veces):
        m = t[rng.integers(0, len(t), len(t))].sum(axis=0)
        pct.append(100 * m[2] / m[1] if m[1] > 0 else np.nan)
        fa.append(m[3] / m[0] * HORAS_DIA if m[0] > 0 else np.nan)
    a = (1 - nivel) / 2
    return {'% avisadas': tuple(np.nanquantile(pct, [a, 1 - a])), 'falsas_24h': tuple(np.nanquantile(fa, [a, 1 - a]))}
