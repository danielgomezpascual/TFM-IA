"""XGBoost mirando el primer minuto de la crisis, en trozos de 12 s (F05.34.TUSZ).

Motivo para cambiar: que cambie cómo se trocea el minuto, cómo se juntan los trozos o cuándo se acepta.

Hasta ahora XGBoost solo veía los primeros 12 s. Aquí ve hasta 60 s, de tres maneras (las candidatas):
    'votación'         un modelo opina de cada trozo por separado y se hace la media de sus balanzas
    'minuto en orden'  un modelo ve los cinco trozos a la vez, uno detrás de otro: puede aprender cómo cambia la crisis
    'solo si duda'     (idea de Dani) si el sistema lo tiene claro, manda él; si duda, manda la votación de todo el minuto
    'solo 12 s'        la gemela: el mismo modelo con el primer trozo. Si no se la gana, el tiempo de más no aporta nada
Un trozo cuenta si lleva al menos MIN_CRISIS_S de crisis (el primero, siempre). Los demás quedan vacíos.
Solo se distingue focal de generalizada: las ausencias las decide su especialista.
"""

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from tfm_comun.clasificacion import focal_o_generalizada as FG
from tfm_comun.clasificacion import tipo_sesion as TS
from tfm_comun.clasificacion.especialista_ausencias import AJUSTES
from tfm_comun.clasificacion.focal_generalizada import media_f1
from tfm_comun.clasificacion.juzgar_mejora import diferencia
from tfm_comun.clasificacion.regla_mejora import CLASES_QUE_DECIDEN
from tfm_comun.linea_base.medidas_clip import medidas_de_clips

TROZO_S, N_TROZOS, MIN_CRISIS_S = 12, 5, 6
SEMILLAS = (42, 43, 44)
CANDIDATAS, GEMELA = ('votación', 'minuto en orden', 'solo si duda'), 'solo 12 s'
GEMELA_DUDA = 'solo si duda, 12 s'          # la gemela de 'solo si duda': en las dudosas manda el modelo de 12 s
DUDA = (0.3, 0.7)                           # duda: da a la generalizada entre un 30 % y un 70 %. Fijado sin mirar resultados
NIVEL = 1 - 0.05 / len(CANDIDATAS)          # más exigente que el 95 %, porque se prueban tres
MAX_BAJADA = 0.005


def trocear(lfft_60, clips, segundos_crisis):
    """(medidas (n, 5, 160), sirve (n, 5)). segundos_crisis: segundos de crisis dentro del clip de 60 s (F05.23)."""
    fin = clips.posicion_s.to_numpy(float) + np.asarray(segundos_crisis, float)
    medidas, sirve = [], np.zeros((len(clips), N_TROZOS), bool)
    for j in range(N_TROZOS):
        medidas.append(medidas_de_clips(np.asarray(lfft_60[:, j * TROZO_S:(j + 1) * TROZO_S], np.float32), 'ninguna'))
        desde = np.maximum(clips.posicion_s.to_numpy(float), j * TROZO_S)
        sirve[:, j] = (np.minimum(fin, (j + 1) * TROZO_S) - desde >= MIN_CRISIS_S) & np.isfinite(medidas[-1]).any(axis=1)
    sirve[:, 0] = True
    medidas = np.stack(medidas, axis=1)
    medidas[~sirve] = np.nan
    return medidas, sirve


def _pesos(es_gn, reparto):
    """Los dos tipos suman lo mismo. reparto: cuánto cuenta cada fila (1 / trozos de su clip: una crisis larga no manda más)."""
    w = np.where(es_gn, reparto / reparto[es_gn].sum(), reparto / reparto[~es_gn].sum())
    return w / w.mean()


def _modelo(semilla):
    return XGBClassifier(objective='binary:logistic', tree_method='hist', random_state=semilla, n_jobs=-1, **AJUSTES)


def aprender(clips, medidas, sirve, avisar=None):
    """({nombre: balanza de cada clip}, balanza de cada trozo (n, 5)). A cada paciente le contesta quien no lo vio."""
    es, cfgn, pliegue = (clips.clase_tang == 'GN').to_numpy(), clips.clase_tang.isin(CLASES_QUE_DECIDEN).to_numpy(), clips.pliegue.to_numpy()
    n = len(clips)
    junto = medidas.reshape(n, -1)
    p = {'minuto en orden': np.zeros(n), GEMELA: np.zeros(n)}
    trozo = np.zeros((n, N_TROZOS))
    for k in np.unique(pliegue):
        a, e = cfgn & (pliegue != k), pliegue == k
        fila, col = np.nonzero(sirve & a[:, None])
        for semilla in SEMILLAS:
            for nombre, x in (('minuto en orden', junto), (GEMELA, medidas[:, 0])):
                p[nombre][e] += _modelo(semilla).fit(x[a], es[a], sample_weight=_pesos(es[a], np.ones(a.sum()))).predict_proba(x[e])[:, 1] / len(SEMILLAS)
            m = _modelo(semilla).fit(medidas[fila, col], es[fila], sample_weight=_pesos(es[fila], 1 / sirve.sum(axis=1)[fila]))
            trozo[e] += m.predict_proba(medidas[e].reshape(-1, medidas.shape[-1]))[:, 1].reshape(-1, N_TROZOS) / len(SEMILLAS)
            if avisar:
                avisar()
    lado = {nombre: FG.en_balanza(v) for nombre, v in p.items()}
    por_trozo = np.where(sirve, FG.en_balanza(trozo), np.nan)
    lado['votación'] = np.nanmean(por_trozo, axis=1)
    return lado, por_trozo


def duda(lado_sistema):
    """Qué clips tiene poco claros el sistema."""
    p = 1 / (1 + np.exp(-np.asarray(lado_sistema, float)))
    return (p > DUDA[0]) & (p < DUDA[1])


def solo_si_duda(lado_sistema, lado_nuevo):
    """La balanza del sistema donde lo tiene claro; la nueva, donde duda."""
    return np.where(duda(lado_sistema), lado_nuevo, lado_sistema)


def juzgar(nuevas, antes, gemela):
    """(tabla, se_acepta) de una candidata, frente al sistema definitivo. nuevas, antes, gemela: {'inicio', 'desplazados': notas}."""
    def texto(v):
        return f'{v:+.3f}'.replace('.', ',')
    con = '{} [{}, {}]'
    auc = TS.diferencia_auc(nuevas['inicio'], antes['inicio'], NIVEL)
    f1 = {e: diferencia(nuevas[e], antes[e], NIVEL) for e in ('inicio', 'desplazados')}
    g_auc, g_f1 = TS.auc_por_paciente(nuevas['inicio']) - TS.auc_por_paciente(gemela['inicio']), media_f1(nuevas['inicio']) - media_f1(gemela['inicio'])
    filas = [('a) la AUC por paciente sube y no es suerte', con.format(*map(texto, auc)), auc[1] > 0),
             ('b) la media F1 CF-GN sube (inicio)', con.format(*map(texto, f1['inicio'])), f1['inicio'][0] > 0),
             (f'c) la media F1 CF-GN no baja más de {texto(MAX_BAJADA)[1:]} (desplazados)', con.format(*map(texto, f1['desplazados'])), f1['desplazados'][0] >= -MAX_BAJADA),
             ('d) gana a su gemela de 12 s en las dos cifras', f'AUC {texto(g_auc)} · F1 {texto(g_f1)}', min(g_auc, g_f1) > 0)]
    tabla = pd.DataFrame(filas, columns=['condición', 'resultado', 'cumple']).set_index('condición')
    tabla['cumple'] = tabla.cumple.astype(bool)
    return tabla, bool(tabla.cumple.all())


def cuando_se_distingue(clips, por_trozo, sirve):
    """La AUC por paciente de cada trozo, con las MISMAS crisis: las que tienen los cinco trozos. Clip del inicio."""
    s = sirve.all(axis=1) & (clips.posicion_s == 0).to_numpy() & clips.clase_tang.isin(CLASES_QUE_DECIDEN).to_numpy()
    c, filas = clips[s], {}
    for j in range(N_TROZOS):
        gn = 1 / (1 + np.exp(-por_trozo[s, j]))
        filas[f'{j * TROZO_S}-{(j + 1) * TROZO_S} s'] = {'AUC por paciente': TS.auc_por_paciente(pd.DataFrame({'patient': c.patient.to_numpy(), 'clase_tang': c.clase_tang.to_numpy(), 'prob_GN': gn, 'prob_CF': 1 - gn})),
                                                         '% focales que llama generalizadas': 100 * (gn > 0.5)[(c.clase_tang == 'CF').to_numpy()].mean(), '% generalizadas que llama focales': 100 * (gn <= 0.5)[(c.clase_tang == 'GN').to_numpy()].mean()}
    return pd.DataFrame(filas).T, int(s.sum()), c.patient.nunique()
