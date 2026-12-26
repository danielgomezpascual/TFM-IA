"""Una segunda opinión para cada aviso, al estilo de ALARM-Net (medRxiv 2026.05.17.26353436, F04.22.TUSZ).

Motivo para cambiar: que cambie qué mira la segunda opinión, cuándo decide o cómo se examina.

En sencillo: el detector es el portero que avisa en cuanto algo le huele raro; la segunda opinión es el encargado que
baja a mirar y decide si se llama de verdad. El portero puede ser más nervioso (listón más bajo), porque hay encargado.

Qué cambia frente a ALARM-Net:
    - Ellos deciden con el aviso entero. Aquí se revisa al nacer y a los 10, 20, 30, 60 y 120 s, siempre solo con lo
      ya visto: así se sabe cuánto retrasa la alarma.
    - XGBoost en vez de CatBoost (son de la misma familia y ya está instalado).
    - Dos versiones: 'nota' (sus 14 medidas, que solo miran la nota) y 'nota + EEG' (más las 79 de medidas.py y el pico de la señal).
    - El vigilante B (la firma de las ausencias) NO pasa por aquí: suena siempre. Se protege a las ausencias.

Para no hacer trampa (turnos dentro de turnos): para examinar el pliegue k, el modelo aprende de los otros 4; y el
listón se elige con notas de modelos que no vieron ni ese pliegue ni el k. Son 5 + 10 modelos pequeños.
"""

from itertools import combinations

import numpy as np
import pandas as pd

from tfm_comun.deteccion.continuo.alarmas import alarmas, medir
from tfm_comun.deteccion.continuo.medir_bien import aviso_propio
from tfm_comun.deteccion.continuo.parametros import CLIP_S, GRUPOS_EQUILIBRIO, HORAS_DIA, SALTO_S
from tfm_comun.deteccion.continuo.turnos import CLAVES, contar_pliegue, elegir_regla
from tfm_comun.deteccion.continuo.vigilantes import unir
from tfm_comun.deteccion.falsas import parametros as P
from tfm_comun.deteccion.ritmo.parametros import LIMITES, MISMAS_FALSAS
from tfm_comun.prediccion.modelos import xgboost_arboles

FORMA = ['max_p', 'mean_p', 'median_p', 'std_p', 'duration_s', 'auc_p', 'start_p', 'end_p', 'slope_p', 'num_peaks']
CATORCE = FORMA + ['pre60_mean_p', 'time_since_prev_s', 'prev_alarm_count', 'alarm_density']     # los nombres del artículo
COLUMNAS_A = ['file', 'inicio_s', 'fin_s', 'aviso_s']


# ---- 1) Los avisos y cuándo se revisan ------------------------------------------------------------------------------

def propuestas(clips, nota):
    """Los avisos del detector con el listón bajo: evento, patient, file, pliegue, inicio_s, fin_s."""
    t = alarmas(clips, nota, P.UMBRAL_PROPUESTA, 1, P.FUSION_PROPUESTA_S, CLIP_S, SALTO_S).drop(columns='aviso_s')
    de = clips.drop_duplicates('file').set_index('file')
    return t.assign(evento=np.arange(len(t)), patient=t.file.map(de.patient), pliegue=t.file.map(de.pliegue).astype(int))


def revisiones(avisos, crisis):
    """Una fila por aviso y revisión, con lo que se sabe en ese momento (de desde_s a hasta_s, principio del último clip).

    toca: 1 = ya toca una crisis; 0 = no tocará ninguna; NaN = la tocará, pero todavía no (no enseña ni a favor ni en
    contra). grupo: el de la crisis que toca.
    """
    partes = [avisos[avisos.inicio_s + r <= avisos.fin_s - CLIP_S + 1e-6].assign(espera_s=r) for r in P.REVISAR_S]
    t = pd.concat(partes, ignore_index=True).sort_values(['evento', 'espera_s']).reset_index(drop=True)
    t['desde_s'], t['hasta_s'] = t.inicio_s, t.inicio_s + t.espera_s
    c = t[['file', 'desde_s', 'hasta_s', 'fin_s']].reset_index().merge(crisis[['file', 'inicio_s', 'fin_s', 'grupo']], on='file', suffixes=('', '_c'))
    c = c[(c.inicio_s < c.fin_s) & (c.fin_s_c > c.desde_s)].sort_values(['index', 'inicio_s'])
    ya = c[c.inicio_s < c.hasta_s + CLIP_S].drop_duplicates('index').set_index('index').grupo
    t['grupo'] = ya.reindex(t.index)
    t['toca'] = np.where(t.index.isin(ya.index), 1.0, np.where(t.index.isin(c['index']), np.nan, 0.0))
    return t


# ---- 2) Las 14 medidas de la nota -----------------------------------------------------------------------------------

def medidas_nota(rev, avisos, clips, nota):
    """Las 14 de ALARM-Net, cada una solo con lo visto hasta esa revisión.

    La nota es un rango (0-1) y en un aviso casi todas pasan de 0,97: se usa -log10(1 - nota), que separa 0,99 de 0,9999.
    """
    s = -np.log10(1 - np.asarray(nota, float) + 1 / len(nota))
    fichero, desde = clips.file.to_numpy(str), clips.clip_desde_s.to_numpy(float)
    cortes = np.r_[0, np.flatnonzero(fichero[1:] != fichero[:-1]) + 1, len(fichero)]
    donde = {fichero[a]: (a, b) for a, b in zip(cortes[:-1], cortes[1:])}
    # La historia: los avisos anteriores del mismo fichero
    a = avisos.sort_values(['file', 'inicio_s'])
    previos = a.groupby('file').cumcount()
    horas = (a.inicio_s - a.file.map({f: desde[i] for f, (i, _) in donde.items()})).clip(lower=60) / 3600
    historia = pd.DataFrame({'time_since_prev_s': a.inicio_s - a.groupby('file').fin_s.shift(), 'prev_alarm_count': previos, 'alarm_density': previos / horas})
    historia.index = a.evento.to_numpy()
    filas = np.full((len(rev), len(FORMA) + 1), np.nan)
    for n, (f, ini, fin) in enumerate(zip(rev.file, rev.desde_s, rev.hasta_s)):
        i, j = donde[f]
        d = desde[i:j]
        p0, p1, p2 = i + np.searchsorted(d, [ini - P.PREVIO_S - 1e-6, ini - 1e-6, fin + 1e-6])
        x = s[p1:p2]
        dura = (len(x) - 1) * SALTO_S
        picos = int(((x[1:-1] > x[:-2]) & (x[1:-1] >= x[2:])).sum()) if len(x) > 2 else 0
        filas[n] = [x.max(), x.mean(), np.median(x), x.std(), dura + CLIP_S, x.sum() * SALTO_S, x[0], x[-1], (x[-1] - x[0]) / dura if dura else 0.0, picos,
                    s[p0:p1].mean() if p1 > p0 else np.nan]
    t = pd.DataFrame(filas, columns=FORMA + ['pre60_mean_p'], index=rev.index)
    for c in historia:
        t[c] = rev.evento.map(historia[c]).to_numpy(float)
    return t[CATORCE]


# ---- 3) Aprender, con turnos dentro de turnos -----------------------------------------------------------------------

def pesos(rev):
    """Cada aviso pesa lo mismo (se reparta en 1 o en 6 revisiones); la mitad del peso para los falsos y la otra para las
    crisis, a partes iguales entre focales, generalizadas y ausencias."""
    w = 1 / rev.groupby('evento').evento.transform('size').to_numpy(float)
    clase = np.where(rev.toca == 0, 'falsa', rev.grupo.astype(object))
    presentes = [g for g in GRUPOS_EQUILIBRIO if (clase == g).any()]
    for g, parte in [('falsa', 0.5)] + [(g, 0.5 / len(presentes)) for g in presentes]:
        es = clase == g
        w[es] *= parte / w[es].sum()
    return w * len(rev)


def entrenar_sin(rev, x, fuera):
    """El modelo que no ha visto los pliegues de `fuera`."""
    usa = (~rev.pliegue.isin(fuera) & rev.toca.notna()).to_numpy()
    r = rev[usa]
    modelo = xgboost_arboles.crear(P.AJUSTES, P.SEMILLA)
    modelo.fit(x[usa], r.toca.to_numpy(int), sample_weight=pesos(r))
    return modelo


def puntuar_por_turnos(rev, x):
    """(examen, estudio, modelos). examen: la opinión de cada fila con un modelo que no vio su pliegue.
    estudio[k]: la de las filas de los OTROS pliegues, con modelos que no vieron ni el suyo ni el k (para elegir el listón)."""
    x, pliegue = np.asarray(x, np.float32), rev.pliegue.to_numpy()
    todos = sorted(int(k) for k in np.unique(pliegue))
    opinar = lambda modelo, es: modelo.predict_proba(x[es])[:, 1]
    examen, estudio, modelos = np.full(len(rev), np.nan), {k: np.full(len(rev), np.nan) for k in todos}, {}
    for k in todos:
        modelos[k] = entrenar_sin(rev, x, [k])
        examen[pliegue == k] = opinar(modelos[k], pliegue == k)
    for j, k in combinations(todos, 2):
        m = entrenar_sin(rev, x, [j, k])
        estudio[k][pliegue == j] = opinar(m, pliegue == j)
        estudio[j][pliegue == k] = opinar(m, pliegue == k)
    return examen, estudio, modelos


# ---- 4) De las opiniones a las alarmas ------------------------------------------------------------------------------

def juntar(al, fusion_s):
    """Une las alarmas del mismo fichero separadas menos de fusion_s (la regla de siempre)."""
    if al.empty:
        return al[COLUMNAS_A]
    al = al.sort_values(['file', 'inicio_s']).reset_index(drop=True)
    previo = al.groupby('file').fin_s.cummax().groupby(al.file).shift()
    grupo = (~(al.inicio_s - previo < fusion_s)).cumsum()
    return al.groupby(grupo).agg(file=('file', 'first'), inicio_s=('inicio_s', 'min'), fin_s=('fin_s', 'max'), aviso_s=('aviso_s', 'min')).reset_index(drop=True)


def aceptadas(rev, opinion, liston, fusion_s):
    """Las alarmas de A: cada aviso suena en la PRIMERA revisión que pasa el listón y dura hasta que acaba."""
    t = rev[np.asarray(opinion) >= liston].drop_duplicates('evento')                 # rev va en orden de evento y espera
    return juntar(pd.DataFrame({'file': t.file, 'inicio_s': t.hasta_s, 'fin_s': t.fin_s, 'aviso_s': t.hasta_s + CLIP_S}), fusion_s)


def _regla(liston):
    return {'umbral': float(liston), 'seguidos': 0.0, 'sube': 0.0, 'baja': 0.0}      # el formato de turnos.py


def rejilla_segunda(rev, opinion, examen, pliegues):
    """Una fila por listón y pliegue, con las columnas de turnos.contar_pliegue()."""
    filas = []
    for k in pliegues:
        es, p = (rev.pliegue == k).to_numpy(), examen['partes'][k]
        r, o, b = rev[es], np.asarray(opinion)[es], p['listo']['al_b']
        for u in P.LISTONES:
            cifras, _, al = medir(unir(aceptadas(r, o, u, p['listo']['fusion_s']), b, p['listo']['fusion_s']), p['crisis'], p['horas'])
            propio = pd.DataFrame({'crisis_id': p['episodios'].crisis_id, 'detectada': aviso_propio(al, p['episodios'])})
            filas.append({**_regla(u), 'pliegue': k, **contar_pliegue(cifras, propio, p['episodios'], p['horas'])})
    return pd.DataFrame(filas)


def juntar_turnos(tabla, turnos):
    """Las cifras de los 5 turnos juntos, leídas de una rejilla: falsas / 24 h y episodios avisados (%)."""
    filas = []
    for k, r in turnos.items():
        t = tabla[(tabla.pliegue == k) & np.logical_and.reduce([np.isclose(tabla[c], r[c]) for c in CLAVES])]
        assert len(t) == 1, f'La regla del pliegue {k} no está en la rejilla.'
        filas.append(t.iloc[0])
    s = pd.DataFrame(filas).drop(columns=CLAVES + ['pliegue']).astype(float).sum()
    return {'falsas / 24 h': s.falsas / s.horas * HORAS_DIA, 'episodios (%)': 100 * s.avisadas / s.crisis,
            **{f'{g} (%)': 100 * s[f'avisadas_{g}'] / s[f'crisis_{g}'] for g in GRUPOS_EQUILIBRIO}}


def curva(tabla_examen, tabla_para_elegir):
    """Una fila por límite de falsas al elegir. tabla_para_elegir(k): la rejilla con la que se elige el turno k.
    Devuelve (DataFrame, {límite: turnos})."""
    filas, reglas, pliegues = [], {}, sorted(int(k) for k in tabla_examen.pliegue.unique())
    for limite in LIMITES:
        try:
            turnos = {k: elegir_regla(tabla_para_elegir(k), [j for j in pliegues if j != k], limite) for k in pliegues}
        except AssertionError:                                                       # ningún listón da tan pocas falsas
            continue
        reglas[limite] = turnos
        filas.append({'límite al elegir': limite, **juntar_turnos(tabla_examen, turnos)})
    assert filas, f'Ningún listón da ≤ {max(LIMITES)} falsas / 24 h.'
    return pd.DataFrame(filas).set_index('límite al elegir'), reglas


def mismas_falsas(tabla_curva, objetivo, maximo):
    """El límite cuyas falsas quedan más cerca del objetivo sin pasarse (como ritmo/juzgar.igualar_falsas): solo mira las falsas."""
    f = tabla_curva['falsas / 24 h']
    valen = f[f <= min(objetivo + MISMAS_FALSAS, maximo) + 1e-9]
    return (valen - objetivo).abs().idxmin() if len(valen) else f.idxmin()


def alarmas_por_turnos(rev, opinion, examen, turnos):
    """Las alarmas de los 5 turnos juntos (A revisada + B tal cual)."""
    partes = []
    for k, r in turnos.items():
        es, listo = (rev.pliegue == k).to_numpy(), examen['partes'][k]['listo']
        partes.append(unir(aceptadas(rev[es], np.asarray(opinion)[es], r['umbral'], listo['fusion_s']), listo['al_b'], listo['fusion_s']))
    return pd.concat(partes, ignore_index=True)


def en_que_se_fija(modelos, columnas, cuantas=12):
    """Las medidas que más usa (media de los 5 modelos, en %)."""
    g = np.mean([xgboost_arboles.pesos_explicativos(m) for m in modelos.values()], axis=0)
    return pd.Series(100 * g, index=columnas).sort_values(ascending=False).head(cuantas)
