"""El mapa de la extensión: en qué canales hay crisis, segundo a segundo, desde que empieza hasta que acaba (F05.36.TUSZ). Idea de Dani.

Motivo para cambiar: que cambie cómo se hace el mapa, qué se mide en él o cuándo se acepta.

    EDF ──► fuerza de 5 bandas por segundo y canal ──► LECTOR DE CANALES ──► mapa (segundos × 16) ──► medidas del mapa ──► tipo
             (30 s de calma + toda la crisis)            ¿hay crisis aquí?      dónde empieza y            XGBoost
                                                                                cuánto se extiende
El lector aprende SOLO con las marcas de las focales. En casi todas las generalizadas TUSZ marca todos los canales: si aprendiera con
ellas, copiaría la etiqueta en vez de mirar. Compara cada canal con su propia calma, y no con los demás canales: si suben todos a la
vez, comparándolos entre sí no destacaría ninguno.
En el examen solo entra el EEG: ninguna marca y ninguna etiqueta.
Nadie se examina con lo que ha visto: ni el lector ni el que decide el tipo (lectores() y mapas()).
"""

import json
from itertools import combinations

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from tfm_comun.adaptador.canales import elegir_canales
from tfm_comun.adaptador.cortes import cortar
from tfm_comun.adaptador.log_fft import log_fft_clips
from tfm_comun.clasificacion import focal_o_generalizada as FG
from tfm_comun.clasificacion import tipo_sesion as TS
from tfm_comun.clasificacion import trozos_crisis as TC
from tfm_comun.clasificacion.focal_generalizada import media_f1
from tfm_comun.clasificacion.juzgar_mejora import diferencia
from tfm_comun.clasificacion.objetivo_canales import canales_en_crisis
from tfm_comun.clasificacion.regla_mejora import CLASES_QUE_DECIDEN
from tfm_comun.dataset.canales import CANALES_BIPOLARES_COMUNES
from tfm_comun.dataset.tusz.edf import leer_edf
from tfm_comun.linea_base.medidas_clip import columnas_banda
from tfm_comun.red.clips.espejo import espejo_canales
from tfm_comun.senal.preprocesado import preprocesar_raw
from tfm_comun.senal.remuestreo import FS_OBJETIVO

CALMA_S, SIN_CONTAR_S, CALENTAR_S = 30, 2, 10     # la calma: de 30 a 2 s antes de la crisis. CALENTAR: para que se asiente el filtro
MAX_CRISIS_S, INICIO_S, GEMELA_S = 300, 5, 12     # crisis más largas: sus primeros 5 min. La gemela solo ve 12 s
MIN_CALMA_S = 5                                   # con menos calma que esto, no se compara (vacío)
SEGUNDOS_POR_CRISIS = 40                          # para enseñar al lector: una crisis larga no manda más que una corta
ENCENDIDO = 0.5                                   # un canal está encendido si el lector le da más de la mitad
AJUSTES_LECTOR = dict(n_estimators=200, max_depth=5, learning_rate=0.07, subsample=0.7, colsample_bytree=0.7, min_child_weight=50)
RECETA = {'calma_s': CALMA_S, 'max_crisis_s': MAX_CRISIS_S, 'calentar_s': CALENTAR_S, 'bandas': 5, 'canales': 16}
IZQUIERDA = np.array([int(''.join(d for d in c.split('-')[0] if d.isdigit())) % 2 == 1 for c in CANALES_BIPOLARES_COMUNES])
CANDIDATAS = ('mapa', 'mapa y forma')
GEMELAS = {c: f'{c}, solo {GEMELA_S} s' for c in CANDIDATAS}
NIVEL = 1 - 0.05 / len(CANDIDATAS)                # más exigente que el 95 %, porque se prueban dos


# ---------------------------------------------------------------- 1. Leer la crisis entera
def leer_crisis(ruta_edf, inicio_s, duracion_s):
    """(fuerza (segundos, 16, 5), segundos de calma que lleva delante). El segundo que sigue a la calma es el primero de la crisis."""
    dura = int(max(1, min(np.ceil(duracion_s), MAX_CRISIS_S)))
    calma = int(min(CALMA_S, np.floor(inicio_s)))
    raw = leer_edf(ruta_edf, max(0.0, inicio_s - calma - CALENTAR_S), inicio_s + dura + 1)
    leido_desde = raw.first_samp / raw.info['sfreq']
    comunes = elegir_canales(preprocesar_raw(raw)[0], 'tusz')
    desde = inicio_s - calma - leido_desde
    largo = calma + dura
    validos = np.array([np.clip(comunes.shape[1] / FS_OBJETIVO - desde, 0, largo)])
    lfft = log_fft_clips(cortar(comunes, FS_OBJETIVO, pd.DataFrame({'desde_s': [desde], 'segundos_validos': validos}), largo), FS_OBJETIVO, validos)[0]
    with np.errstate(all='ignore'):
        return np.stack([lfft[..., c].astype(np.float32).mean(axis=-1) for c in columnas_banda().values()], axis=-1), calma


def preparar(crisis, edf_de, carpeta, progreso=lambda x, **k: x):
    """(fuerza, marcas, tabla, leído de disco). Todas las crisis una detrás de otra; tabla dice qué filas son de cada una.

    fuerza: (segundos, 16, 5). marcas: (segundos, 16), 1 si TUSZ marcó crisis ahí (solo para ENSEÑAR al lector y para juzgarlo).
    tabla: crisis_id, desde, calma, hasta (filas), error. crisis: crisis_id, file, clip_desde_edf_s (su inicio) y duracion_s.
    """
    ruta, origen = carpeta / 'crisis_enteras_tusz', {**RECETA, 'crisis': int(len(crisis))}
    if all(ruta.with_suffix(s).exists() for s in ('.npz', '.csv', '.json')) and json.loads(ruta.with_suffix('.json').read_text(encoding='utf-8')) == origen:
        tabla = pd.read_csv(ruta.with_suffix('.csv'), keep_default_na=False)
        if np.array_equal(tabla.crisis_id.to_numpy(str), crisis.crisis_id.to_numpy(str)):
            with np.load(ruta.with_suffix('.npz')) as d:
                return d['fuerza'], d['marcas'], tabla, True
    fuerza, marcas, filas, van = [], [], [], 0
    for c in progreso(list(crisis.itertuples()), desc='crisis enteras'):
        try:
            x, calma = leer_crisis(edf_de[c.file], float(c.clip_desde_edf_s), float(c.duracion_s))
            m = canales_en_crisis(pd.DataFrame({'file': [c.file], 'clip_desde_edf_s': [c.clip_desde_edf_s - calma]}), edf_de, pasos=len(x))[0]
            error = ''
        except Exception as e:                                                    # noqa: BLE001 (se apunta y se sigue)
            x, m, calma, error = np.full((1, 16, 5), np.nan, np.float32), np.zeros((1, 16), np.float32), 0, f'{type(e).__name__}: {e}'[:200]
        filas.append({'crisis_id': c.crisis_id, 'desde': van, 'calma': calma, 'hasta': van + len(x), 'error': error})
        van += len(x)
        fuerza.append(x)
        marcas.append(m.astype(np.uint8))
    fuerza, marcas, tabla = np.concatenate(fuerza), np.concatenate(marcas), pd.DataFrame(filas)
    if (tabla.error == '').all():                                                 # con errores no se guarda: la próxima vez se vuelve a leer
        carpeta.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(ruta.with_suffix('.npz'), fuerza=fuerza, marcas=marcas)
        tabla.to_csv(ruta.with_suffix('.csv'), index=False)
        ruta.with_suffix('.json').write_text(json.dumps(origen, indent=4, ensure_ascii=False), encoding='utf-8')
    return fuerza, marcas, tabla, False


# ---------------------------------------------------------------- 2. El lector de canales
def _suavizar(x, ventana):
    """Media de cada segundo con sus vecinos (ventana impar), sin contar los vacíos."""
    vale = np.isfinite(x)
    suma, cuenta = (np.concatenate([np.zeros((1, *x.shape[1:])), np.cumsum(v, axis=0, dtype=float)]) for v in (np.where(vale, x, 0), vale))
    t = np.arange(len(x))
    a, b = np.maximum(t - ventana // 2, 0), np.minimum(t + ventana // 2 + 1, len(x))
    with np.errstate(all='ignore'):
        return ((suma[b] - suma[a]) / (cuenta[b] - cuenta[a])).astype(np.float32)


def rasgos_canal(fuerza, tabla):
    """(segundos, 16, 15): lo que ve el lector de cada segundo y canal: su fuerza ahora, la de los 5 s de alrededor y cuánto sube sobre su calma."""
    salida = np.full((*fuerza.shape[:2], 15), np.nan, np.float32)
    for c in tabla.itertuples():
        x = fuerza[c.desde:c.hasta]
        suave = _suavizar(x, 5)
        calma = x[:max(c.calma - SIN_CONTAR_S, 0)]
        with np.errstate(all='ignore'):
            normal = np.median(calma, axis=0) if len(calma) >= MIN_CALMA_S else np.full(x.shape[1:], np.nan, np.float32)
        salida[c.desde:c.hasta] = np.concatenate([x, suave, suave - normal], axis=-1)
    return salida


def lectores(rasgos, marcas, tabla, crisis, semilla=42, avisar=None):
    """{pliegues que NO ha visto: lector}: uno por cada pliegue y uno por cada pareja de pliegues. Solo aprenden de las focales."""
    rng, focal, pliegue = np.random.default_rng(semilla), (crisis.clase_tang == 'CF').to_numpy(), crisis.pliegue.to_numpy()
    elegidos = [np.sort(rng.choice(np.arange(c.desde, c.hasta), min(SEGUNDOS_POR_CRISIS, c.hasta - c.desde), replace=False)) for c in tabla.itertuples()]
    todos, salida = sorted(int(k) for k in np.unique(pliegue)), {}
    for fuera in [*((k,) for k in todos), *combinations(todos, 2)]:
        filas = np.concatenate([elegidos[i] for i in np.flatnonzero(focal & ~np.isin(pliegue, fuera))])
        x, y = rasgos[filas].reshape(-1, rasgos.shape[-1]), marcas[filas].reshape(-1)
        con_senal = np.isfinite(x[:, 0])
        salida[frozenset(fuera)] = XGBClassifier(objective='binary:logistic', tree_method='hist', random_state=semilla, n_jobs=-1, **AJUSTES_LECTOR).fit(x[con_senal], y[con_senal])
        if avisar:
            avisar()
    return salida


def _leer(lector, rasgos):
    p = lector.predict_proba(rasgos.reshape(-1, rasgos.shape[-1]))[:, 1].reshape(rasgos.shape[:2])
    return np.where(np.isfinite(rasgos[..., 0]), p, np.nan).astype(np.float32)     # un canal sin señal no se inventa


def mapas(los_lectores, rasgos, tabla, crisis):
    """{pliegue k: mapa (segundos, 16)} para examinar a k. Las crisis de k las lee un lector que no vio a k; las del pliegue j, con las
    que aprende el que decide el tipo, un lector que no vio ni a j ni a k. Así nada de lo que se usa para examinar a k ha visto a k."""
    por_segundo = np.repeat(crisis.pliegue.to_numpy(), (tabla.hasta - tabla.desde).to_numpy())
    salida = {}
    for k in sorted(int(v) for v in crisis.pliegue.unique()):
        m = np.full(rasgos.shape[:2], np.nan, np.float32)
        for j in np.unique(por_segundo):
            s = por_segundo == j
            m[s] = _leer(los_lectores[frozenset({k, int(j)})], rasgos[s])
        salida[k] = m
    return salida


# ---------------------------------------------------------------- 3. Las medidas del mapa
def _medidas(p):
    """Lo que un médico miraría, en números. p: (segundos de crisis, 16). No se le da cuánto dura la crisis."""
    p = _suavizar(p, 3)
    hay = np.isfinite(p).any(axis=0)
    if hay.sum() < 2:
        return {}
    with np.errstate(all='ignore'):
        cuantos = np.nanmean(p, axis=1)                                           # parte de la cabeza en crisis, en cada segundo
        al_inicio, al_final, todo = (np.nanmean(v, axis=0) for v in (p[:INICIO_S], p[-INICIO_S:], p))
        lado = lambda v: abs(np.nanmean(v[IZQUIERDA]) - np.nanmean(v[~IZQUIERDA]))
        encendido = p > ENCENDIDO
        llegan = encendido.any(axis=0)
        cuando = np.where(llegan, encendido.argmax(axis=0), np.nan)
        primero = {s: np.nanmin(cuando[m]) if np.isfinite(cuando[m]).any() else np.nan for s, m in (('i', IZQUIERDA), ('d', ~IZQUIERDA))}
        orden, espejo = np.sort(al_inicio[hay])[::-1], np.asarray(espejo_canales())
        ambos = hay & hay[espejo]
        sube = cuantos.max() - cuantos[:INICIO_S].mean()
    m = {'al inicio: parte de la cabeza': cuantos[:INICIO_S].mean(), 'máximo: parte de la cabeza': cuantos.max(), 'al final: parte de la cabeza': cuantos[-INICIO_S:].mean(),
         'en toda la crisis: parte de la cabeza': cuantos.mean(), 'cuánto se extiende': sube, 'canales que se encienden': llegan[hay].mean(),
         'canales encendidos al inicio': encendido[:INICIO_S, hay].any(axis=0).mean(), 'parte del tiempo con más de media cabeza': (np.nanmean(encendido[:, hay], axis=1) > 0.5).mean(),
         'un lado manda, al inicio': lado(al_inicio), 'un lado manda, al final': lado(al_final), 'un lado manda, en toda la crisis': lado(todo),
         'el canal más encendido al inicio, frente al resto': orden[0] - orden[1:].mean(), 'los 4 más encendidos al inicio, frente al resto': orden[:4].mean() - orden[4:].mean() if len(orden) > 4 else np.nan,
         'segundos entre el primer canal y el típico': np.nanmedian(cuando) - np.nanmin(cuando) if llegan.any() else np.nan,
         'segundos entre un lado y el otro': abs(primero['i'] - primero['d']),
         'diferencia con el canal espejo': np.nanmean(np.abs(p[:, ambos] - p[:, espejo][:, ambos])) if ambos.any() else np.nan,
         'sigue donde empezó': np.corrcoef(al_inicio[hay], al_final[hay])[0, 1] if al_inicio[hay].std() > 0 and al_final[hay].std() > 0 else np.nan}
    return m


def medidas_del_mapa(mapa, tabla, segundos=None):
    """Una fila por crisis. segundos: si se da, solo los primeros (la gemela)."""
    filas = [_medidas(mapa[c.desde + c.calma:c.hasta][:segundos]) for c in tabla.itertuples()]
    return pd.DataFrame(filas).astype(float).reindex(columns=NOMBRES)


NOMBRES = list(_medidas(np.random.default_rng(0).random((20, 16), np.float32)))


# ---------------------------------------------------------------- 4. El tipo
def aprender(los_mapas, tabla, crisis, forma, avisar=None):
    """({nombre: balanza de cada crisis}, medidas del mapa con que se examina a cada una). forma: las 160 medidas de los primeros 12 s."""
    es, cfgn, pliegue = (crisis.clase_tang == 'GN').to_numpy(), crisis.clase_tang.isin(CLASES_QUE_DECIDEN).to_numpy(), crisis.pliegue.to_numpy()
    p, vistas = {n: np.zeros(len(crisis)) for n in (*CANDIDATAS, *GEMELAS.values())}, pd.DataFrame(np.nan, index=range(len(crisis)), columns=NOMBRES)
    for k, mapa in los_mapas.items():
        a, e = cfgn & (pliegue != k), pliegue == k
        entera, corta = medidas_del_mapa(mapa, tabla), medidas_del_mapa(mapa, tabla, GEMELA_S)
        vistas[e] = entera[e]
        w = TC._pesos(es[a], np.ones(a.sum()))
        for nombre, x in ((CANDIDATAS[0], entera.to_numpy()), (GEMELAS[CANDIDATAS[0]], corta.to_numpy()), (CANDIDATAS[1], np.hstack([entera, forma])), (GEMELAS[CANDIDATAS[1]], np.hstack([corta, forma]))):
            for semilla in TC.SEMILLAS:
                p[nombre][e] += TC._modelo(semilla).fit(x[a], es[a], sample_weight=w).predict_proba(x[e])[:, 1] / len(TC.SEMILLAS)
        if avisar:
            avisar()
    return {n: FG.en_balanza(v) for n, v in p.items()}, vistas


# ---------------------------------------------------------------- 5. La regla (fijada el 2026-12-24, antes de ejecutar)
def sin_cada_paciente(nuevas, antes):
    """Cuánto sube la media F1 CF-GN quitando a cada paciente. Si se cae al quitar a uno, la mejora era de ese paciente."""
    return pd.Series({p: media_f1(nuevas[nuevas.patient != p]) - media_f1(antes[antes.patient != p]) for p in antes.patient[antes.clase_tang.isin(CLASES_QUE_DECIDEN)].unique()}).sort_values()


def juzgar(nuevas, antes, gemela):
    """(tabla, se_acepta) de una candidata, frente al sistema definitivo. Todas son notas de las mismas crisis."""
    def texto(v):
        return f'{v:+.3f}'.replace('.', ',')
    con = '{} [{}, {}]'
    auc, f1 = TS.diferencia_auc(nuevas, antes, NIVEL), diferencia(nuevas, antes, NIVEL)
    g_auc, g_f1 = TS.auc_por_paciente(nuevas) - TS.auc_por_paciente(gemela), media_f1(nuevas) - media_f1(gemela)
    uno = sin_cada_paciente(nuevas, antes)
    filas = [('a) la AUC por paciente sube y no es suerte', con.format(*map(texto, auc)), auc[1] > 0),
             ('b) la media F1 CF-GN sube', con.format(*map(texto, f1)), f1[0] > 0),
             (f'c) gana a su gemela de {GEMELA_S} s en las dos cifras', f'AUC {texto(g_auc)} · F1 {texto(g_f1)}', min(g_auc, g_f1) > 0),
             ('d) sigue subiendo quite al paciente que quite', f'lo peor, sin {uno.index[0]}: {texto(uno.iloc[0])}', uno.iloc[0] > 0)]
    tabla = pd.DataFrame(filas, columns=['condición', 'resultado', 'cumple']).set_index('condición')
    tabla['cumple'] = tabla.cumple.astype(bool)
    return tabla, bool(tabla.cumple.all())
