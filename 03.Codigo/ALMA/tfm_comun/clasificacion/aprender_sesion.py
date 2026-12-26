"""Aprender por sesión: que el modelo vea, junto a cada crisis, cómo son las demás crisis de su sesión (F05.28.TUSZ).

Motivo para cambiar: que cambie qué se le enseña de la sesión, cómo se hace el control o cuándo se acepta.

Por qué: en F05.27 se vio que la mayoría de los fallos que quedan son sesiones enteras falladas. Promediar las respuestas ya no
puede arreglarlas; quizá sí un modelo que aprenda mirando la sesión.

    medidas_de_la_sesion()   320 números por clip: la media y la variación de las 160 medidas de forma en las OTRAS crisis de la
                             sesión. Si no hay otras, quedan vacíos (XGBoost sabe trabajar con huecos). No usa etiquetas.
    barajar_sesiones()       el control: las crisis de cada paciente, repartidas al azar entre sus sesiones
    aprender()               un XGBoost por pliegue y semilla que solo distingue focal de generalizada
    tipo_definitivo()        su balanza se promedia con la del sistema y, después, con la de toda la sesión (F05.27)
    sesiones_falladas()      cuántas sesiones de un solo tipo se fallan enteras: lo que se quiere arreglar
    juzgar()                 la regla, fijada el 2026-12-23 ANTES de entrenar
"""

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from tfm_comun.clasificacion import focal_o_generalizada as FG
from tfm_comun.clasificacion import tipo_sesion as TS
from tfm_comun.clasificacion.especialista_ausencias import AJUSTES
from tfm_comun.clasificacion.focal_generalizada import media_f1
from tfm_comun.clasificacion.juzgar_mejora import ausencias_acertadas, diferencia
from tfm_comun.clasificacion.regla_mejora import CLASES_QUE_DECIDEN, MAX_AUSENCIAS_PERDIDAS

SEMILLAS = (42, 43, 44)         # se aprende tres veces y se hace la media: así pesa menos la suerte de un entrenamiento
REPARTOS = 5                    # sesiones barajadas de cinco maneras distintas
N_FORMA = 160
CANDIDATA = 'con la sesión'


# ── Lo que ve el modelo ──────────────────────────────────────────────────────────────────────────────────────────────
def medidas_de_la_sesion(clips, forma, sesion=None):
    """(n, 320): media y variación (desviación típica) de cada medida en las OTRAS crisis de la sesión, en la misma posición del clip.

    Con una sola crisis en la sesión, todo vacío (NaN); con dos, hay media pero no variación.
    sesion: a qué sesión va cada fila; si no se da, la suya.
    """
    sesion = TS.nombre_sesion(clips) if sesion is None else sesion
    grupo = pd.factorize(pd.Series(sesion).astype(str) + '|' + clips.posicion_s.astype(str).to_numpy())[0]
    x, hay = np.nan_to_num(np.asarray(forma, np.float64)), np.isfinite(forma)

    def suma(v):
        total = np.zeros((grupo.max() + 1, v.shape[1]))
        np.add.at(total, grupo, v)
        return total[grupo] - v                                 # la suma del grupo sin esta crisis
    cuantas, s1, s2 = suma(hay.astype(float)), suma(x), suma(x * x)
    media = np.divide(s1, cuantas, out=np.full_like(s1, np.nan), where=cuantas >= 1)
    varianza = np.divide(s2, cuantas, out=np.full_like(s2, np.nan), where=cuantas >= 2) - media ** 2
    return np.concatenate([media, np.sqrt(np.maximum(varianza, 0))], axis=1).astype(np.float32)


def barajar_sesiones(clips, semilla):
    """A qué sesión va cada fila si las crisis de cada paciente se reparten al azar entre sus sesiones (del mismo tamaño).
    Los cuatro clips de una crisis van siempre juntos."""
    rng = np.random.default_rng(semilla)
    crisis = clips.assign(sesion=TS.nombre_sesion(clips)).drop_duplicates('crisis_original')[['crisis_original', 'patient', 'sesion']].reset_index(drop=True)
    nueva = crisis.sesion.to_numpy().copy()
    for i in crisis.groupby('patient').indices.values():
        nueva[i] = nueva[i][rng.permutation(len(i))]
    return clips.crisis_original.map(dict(zip(crisis.crisis_original, nueva))).to_numpy()


# ── Aprender ─────────────────────────────────────────────────────────────────────────────────────────────────────────
def aprender(clips, x, semillas=None, avisar=None):
    """(balanza de cada clip, modelos). La balanza es la media de las semillas; a cada paciente le contesta quien no lo vio.

    modelos: {(semilla, pliegue): XGBoost}. avisar: función que se llama al acabar cada modelo (para la barra de progreso).
    """
    sirve, es = clips.clase_tang.isin(CLASES_QUE_DECIDEN).to_numpy(), (clips.clase_tang == 'GN').to_numpy()
    modelos, balanzas = {}, []
    for semilla in (SEMILLAS if semillas is None else semillas):
        p = np.full(len(clips), np.nan)
        for k in sorted(int(v) for v in clips.pliegue.unique()):
            examen = (clips.pliegue == k).to_numpy()
            a = sirve & ~examen
            y = es[a].astype(int)
            peso = np.where(y == 1, len(y) / (2 * y.sum()), len(y) / (2 * (len(y) - y.sum())))
            m = XGBClassifier(objective='binary:logistic', tree_method='hist', random_state=semilla, n_jobs=-1, **AJUSTES).fit(x[a], y, sample_weight=peso)
            p[examen] = m.predict_proba(x[examen])[:, 1]
            modelos[semilla, k] = m
            if avisar:
                avisar()
        assert np.isfinite(p).all()
        balanzas.append(FG.en_balanza(p))
    return np.mean(balanzas, axis=0), modelos


def tipo_definitivo(balanza, provisional, clips, nombre):
    """Las notas al cerrar la sesión: balanza del sistema y del modelo nuevo a medias, y media de toda la sesión (la de verdad)."""
    lado = (FG.lado_del_sistema(provisional) + balanza) / 2
    return FG.juntar(provisional, TS.con_toda_la_sesion(lado, provisional, clips), nombre)


# ── Lo que se quiere arreglar ────────────────────────────────────────────────────────────────────────────────────────
def sesiones_falladas(notas, clips):
    """(tabla por sesión de un solo tipo, resumen). Solo focales y generalizadas; clip del inicio."""
    n = notas.assign(sesion=TS.nombre_sesion(clips))[notas.clase_tang.isin(CLASES_QUE_DECIDEN).to_numpy()]
    t = n.groupby('sesion').agg(patient=('patient', 'first'), clase=('clase_tang', 'first'), tipos=('clase_tang', 'nunique'), crisis=('acierto', 'size'), aciertos=('acierto', 'sum'))
    t = t[t.tipos == 1].drop(columns='tipos')
    enteras = t[t.aciertos == 0]
    return t, {'falladas enteras': len(enteras), 'crisis en ellas': int(enteras.crisis.sum()), 'pacientes': enteras.patient.nunique(), 'acertadas enteras': int((t.aciertos == t.crisis).sum()), 'sesiones': len(t)}


# ── La regla ─────────────────────────────────────────────────────────────────────────────────────────────────────────
def cifras(notas):
    return {'AUC por paciente': TS.auc_por_paciente(notas), 'media F1 CF-GN': media_f1(notas)}


def juzgar(nuevas, antes, gemela, barajadas):
    """(tabla de condiciones, se_acepta).

    nuevas, antes: {'inicio', 'desplazados': notas}; antes es el tipo definitivo de F05.27.
    gemela: notas del inicio del mismo modelo SIN las medidas de la sesión. barajadas: lista de notas del inicio, una por reparto.
    """
    def texto(v):
        return f'{v:+.3f}'.replace('.', ',')
    auc = TS.diferencia_auc(nuevas['inicio'], antes['inicio'])
    f1 = {e: diferencia(nuevas[e], antes[e], TS.NIVEL) for e in ('inicio', 'desplazados')}
    perdidas = ausencias_acertadas(antes['inicio']) - ausencias_acertadas(nuevas['inicio'])
    nueva, otra = cifras(nuevas['inicio']), cifras(gemela)
    d_gemela = {c: nueva[c] - otra[c] for c in nueva}
    d_azar = nueva['media F1 CF-GN'] - np.mean([media_f1(b) for b in barajadas])
    con = '{} [{}, {}]'
    filas = [('a) la AUC por paciente sube y no es suerte', con.format(*map(texto, auc)), auc[1] > 0),
             ('b) la media F1 CF-GN sube (inicio)', con.format(*map(texto, f1['inicio'])), f1['inicio'][0] > 0),
             (f'c) la media F1 CF-GN no baja más de {texto(TS.MAX_BAJADA_F1)[1:]} (desplazados)', con.format(*map(texto, f1['desplazados'])), f1['desplazados'][0] >= -TS.MAX_BAJADA_F1),
             (f'd) no pierde más de {MAX_AUSENCIAS_PERDIDAS} ausencias', f'pierde {perdidas}', perdidas <= MAX_AUSENCIAS_PERDIDAS),
             ('e) gana a su gemela en las dos cifras', f'AUC {texto(d_gemela["AUC por paciente"])} · F1 {texto(d_gemela["media F1 CF-GN"])}', min(d_gemela.values()) > 0),
             ('f) gana a las sesiones barajadas (media F1)', texto(d_azar), d_azar > 0)]
    tabla = pd.DataFrame(filas, columns=['condición', 'resultado', 'cumple']).set_index('condición')
    tabla['cumple'] = tabla.cumple.astype(bool)
    return tabla, bool(tabla.cumple.all())
