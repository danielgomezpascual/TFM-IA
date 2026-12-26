"""Cómo ARRANCA una crisis: qué canal empieza antes, cuánto tardan los demás y si los dos lados van a la vez (F05.21.TUSZ).

Motivo para cambiar: que cambie cómo se mide el arranque de un clip.

Una focal empieza en un sitio y se extiende; una generalizada empieza en los dos lados a la vez. La log-FFT de los modelos va de
segundo en segundo y no puede ver diferencias de décimas. Aquí se mide en el EEG original, cada 1/16 de segundo.
    - No depende de la fuerza de la señal: multiplicar el clip por cualquier número da las mismas medidas.
    - El arranque se busca desde 1 s antes del clip. Los 10 s de antes, si los hay, solo sirven para saber cómo es la calma:
      así un chispazo suelto de un canal, antes de la crisis, no cuenta como arranque.

    medidas_de_tramo(tramo, antes) -> las medidas de un trozo (NOMBRES, en ese orden; PREGUNTA las explica)
    preparar(clips, edf_de, guardar_en) -> una fila por clip, leyendo los EDF una sola vez
"""

import numpy as np

from tfm_comun.adaptador.canales import elegir_canales
from tfm_comun.adaptador.parametros import clip_s
from tfm_comun.clasificacion.parametros import CALENTAR_DESPLAZADOS_S
from tfm_comun.dataset.canales import CANALES_BIPOLARES_COMUNES as CANALES
from tfm_comun.dataset.tusz.edf import leer_edf
from tfm_comun.senal.preprocesado import preprocesar_raw
from tfm_comun.senal.remuestreo import FS_OBJETIVO as FS

ANTES_S, VENTANA_S, PASO = 10, 0.5, FS // 16        # la energía se mide en ventanas de 0,5 s, cada 1/16 de segundo
SUBIDA_MINIMA = np.log10(2)                         # un canal participa si su amplitud llega al doble de su calma
JUNTOS_S, INICIO_S, DESFASE_MAX_S = 0.5, 2, 0.1
BUSCAR_DESDE_S, SEGUIDO_S = 1, 1                    # se busca desde 1 s antes del clip; la subida tiene que durar 1 s
PREGUNTA = {
    'participan': '¿en cuántos canales se nota? (parte)',
    'juntos': '¿cuántos arrancan en el primer medio segundo? (parte)',
    'hasta_mitad': '¿cuánto tarda en llegar a la mitad de los canales? (s)',
    'hasta_casi_todos': '¿y al 80 %? (s)',
    'lado_tiempo': '¿cuánto se adelanta un lado al otro? (s)',
    'lado_primero': '¿los que arrancan primero son del mismo lado?',
    'lado_subida': '¿sube más un lado que el otro?',
    'espejo_tiempo': '¿cuánto se adelanta cada canal a su espejo? (s)',
    'espejo_subida': '¿cuánto sube de más el canal que más se sale de su espejo?',
    'foco_inicio': '¿qué parte de la subida se llevan 3 canales, en el primer segundo?',
    'foco_clip': '¿y en todo el clip?',
    'parecido_inicio': '¿se parece la onda de cada canal a la de su espejo, al arrancar?',
    'parecido_clip': '¿y en todo el clip?',
    'parecido_cambio': '¿se parecen más que en la calma?',
    'desfase_inicio': '¿cuánto se retrasa la onda de un lado al otro, al arrancar? (ms)',
    'desfase_clip': '¿y en todo el clip? (ms)',
    'a_la_vez_inicio': '¿van todos los canales a la vez, al arrancar?',
    'a_la_vez_clip': '¿y en todo el clip?',
    'a_la_vez_cambio': '¿van más a la vez que en la calma?',
}
NOMBRES = list(PREGUNTA)
IZQUIERDA = np.array([i for i, c in enumerate(CANALES) if int(c[-1]) % 2])
_CAMBIO = str.maketrans('12345678', '21436587')
ESPEJO = np.array([CANALES.index(CANALES[i].translate(_CAMBIO)) for i in IZQUIERDA])        # FP1-F7 -> FP2-F8
_LADO = np.isin(np.arange(len(CANALES)), IZQUIERDA)


def _a_la_vez(x):
    """Parte de la señal que es común a todos los canales (1/canales = cada uno va a lo suyo; 1 = todos igual)."""
    c = np.nan_to_num(np.corrcoef(x))
    return float(np.linalg.eigvalsh(c)[-1] / len(c))


def _espejos(x, pares):
    """(parecido, desfase en ms) de cada canal con su espejo: el mejor encaje moviendo la onda como mucho DESFASE_MAX_S."""
    a, b = (x[p] - x[p].mean(1, keepdims=True) for p in pares)
    n, tope = 2 * x.shape[1], int(DESFASE_MAX_S * FS)
    cruz = np.fft.irfft(np.fft.rfft(a, n) * np.conj(np.fft.rfft(b, n)), n)
    cruz = np.concatenate([cruz[:, -tope:], cruz[:, :tope + 1]], axis=1) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-12)[:, None]
    mejor = np.abs(cruz).argmax(1)
    return float(np.median(np.abs(cruz).max(1))), float(np.median(np.abs(mejor - tope)) * 1000 / FS)


def medidas_de_tramo(tramo, antes=ANTES_S * FS):
    """tramo: (16 canales, muestras a 256 Hz): 'antes' muestras de antes y los 12 s del clip. Devuelve len(NOMBRES) números."""
    x = np.asarray(tramo, np.float64)
    con_senal = np.abs(x).max(0) > 0.01 * x.std()                                           # hay ficheros que empiezan con la señal plana
    plano = int(con_senal.argmax()) if con_senal.any() else 0
    x, antes = x[:, plano:], max(0, antes - plano)
    vivos = x.std(axis=1) > 0
    if vivos.sum() < 4 or x.shape[1] < 4 * FS:
        return np.full(len(NOMBRES), np.nan, np.float32)
    # 1) La amplitud de cada canal, 16 veces por segundo, comparada con su propia calma (el 20 % más tranquilo)
    ancho = int(VENTANA_S * FS)
    suma = np.concatenate([np.zeros((len(x), 1)), np.cumsum((x - x.mean(1, keepdims=True)) ** 2, axis=1)], axis=1)
    i = np.arange(0, x.shape[1] - ancho + 1, PASO)
    e = 0.5 * np.log10(np.maximum((suma[:, i + ancho] - suma[:, i]) / ancho, 1e-9 * np.maximum(x.var(1), 1e-30)[:, None]))
    e = e - np.quantile(e, 0.2, axis=1, keepdims=True)
    subida = np.where(vivos, np.quantile(e[:, max(0, antes // PASO - 1):], 0.95, axis=1), 0)
    # 2) Cuándo arranca cada canal: la primera vez que hace la mitad de su subida y la mantiene SEGUIDO_S
    b = max(0, (antes - BUSCAR_DESDE_S * FS) // PASO)
    encima = e[:, b:] >= 0.5 * subida[:, None]
    k = int(SEGUIDO_S * FS / PASO)
    seguidas = np.concatenate([np.zeros((len(x), 1)), np.cumsum(encima, axis=1)], axis=1)
    dura = (seguidas[:, k:] - seguidas[:, :-k]) == k
    participa = vivos & (subida >= SUBIDA_MINIMA) & dura.any(1)
    if participa.sum() < 4:                                                                 # apenas se nota: los 4 que más suben
        participa = np.isin(np.arange(len(x)), np.argsort(-np.where(vivos & dura.any(1), subida, -1))[:4]) & vivos & dura.any(1)
    if not participa.any():
        return np.full(len(NOMBRES), np.nan, np.float32)
    cuando = np.where(participa, (b + dura.argmax(1)) * PASO / FS, np.nan)
    primero = np.nanmin(cuando)
    tarda = np.sort(cuando[participa] - primero)
    # 3) Los dos lados
    ambos = participa[_LADO].any() and participa[~_LADO].any()
    pares = participa[IZQUIERDA] & participa[ESPEJO]
    vivos_par = vivos[IZQUIERDA] & vivos[ESPEJO]
    primeros = participa & (np.nan_to_num(cuando, nan=np.inf) - primero <= JUNTOS_S)
    # 4) En cuántos canales se concentra
    def foco(nivel):
        s = np.sort(np.maximum(10 ** nivel[vivos] - 1, 0))[::-1]
        return s[:3].sum() / s.sum() if s.sum() > 0 else np.nan
    w = int(primero * FS / PASO)
    # 5) Las ondas: al arrancar, en todo el clip y en la calma
    desde = min(int(primero * FS), x.shape[1] - INICIO_S * FS)
    inicio, clip = x[:, desde:desde + INICIO_S * FS], x[:, -min(x.shape[1], 12 * FS):]
    m = int(INICIO_S * FS / PASO)
    media = np.convolve(e[vivos].mean(0), np.ones(m) / m, 'valid')
    c = int(media.argmin()) * PASO
    calma = x[:, c:c + INICIO_S * FS]
    ondas = [(_espejos(t, (IZQUIERDA[vivos_par], ESPEJO[vivos_par])) if vivos_par.any() else (np.nan, np.nan)) + (_a_la_vez(t[vivos]),) for t in (inicio, clip, calma)]
    valores = {
        'participan': (vivos & (subida >= SUBIDA_MINIMA)).sum() / vivos.sum(), 'juntos': (tarda <= JUNTOS_S).sum() / vivos.sum(),
        'hasta_mitad': tarda[(len(tarda) - 1) // 2], 'hasta_casi_todos': tarda[int(np.ceil(0.8 * len(tarda))) - 1],
        'lado_tiempo': abs(np.nanmedian(cuando[_LADO]) - np.nanmedian(cuando[~_LADO])) if ambos else np.nan,
        'lado_primero': abs(2 * _LADO[primeros].mean() - 1), 'lado_subida': abs(subida[_LADO & vivos].mean() - subida[~_LADO & vivos].mean()) if (_LADO & vivos).any() and (~_LADO & vivos).any() else np.nan,
        'espejo_tiempo': np.median(np.abs(cuando[IZQUIERDA] - cuando[ESPEJO])[pares]) if pares.any() else np.nan,
        'espejo_subida': np.abs(subida[IZQUIERDA] - subida[ESPEJO])[vivos_par].max() if vivos_par.any() else np.nan,
        'foco_inicio': foco(e[:, w:w + FS // PASO].mean(1)), 'foco_clip': foco(subida),
        'parecido_inicio': ondas[0][0], 'parecido_clip': ondas[1][0], 'parecido_cambio': ondas[0][0] - ondas[2][0],
        'desfase_inicio': ondas[0][1], 'desfase_clip': ondas[1][1],
        'a_la_vez_inicio': ondas[0][2], 'a_la_vez_clip': ondas[1][2], 'a_la_vez_cambio': ondas[0][2] - ondas[2][2],
    }
    return np.array([valores[n] for n in NOMBRES], np.float32)


def leer_tramos(ruta_edf, desde_s, corpus):
    """Para cada clip (empieza en desde_s del EDF), (trozo, muestras de antes): hasta ANTES_S segundos de antes y los 12 s del clip."""
    largo, desde_s = clip_s(corpus), np.asarray(desde_s, float)
    raw = leer_edf(ruta_edf, max(0.0, desde_s.min() - ANTES_S - CALENTAR_DESPLAZADOS_S), desde_s.max() + largo + 1)
    leido_desde = raw.first_samp / raw.info['sfreq']
    senal = elegir_canales(preprocesar_raw(raw)[0], corpus)
    i = np.round((desde_s - leido_desde) * FS).astype(int)
    return [(senal[:, max(0, a - ANTES_S * FS):a + largo * FS], min(a, ANTES_S * FS)) for a in i]


def preparar(clips, edf_de, guardar_en, corpus='tusz', progreso=lambda x, **k: x):
    """(clips, len(NOMBRES)), en el orden de clips. Se guarda; la segunda vez se lee de disco."""
    ruta = guardar_en.with_suffix('.npz')
    if ruta.exists():
        d = np.load(ruta, allow_pickle=False)
        if np.array_equal(d['crisis_id'], clips.crisis_id.to_numpy(str)) and list(d['nombres']) == NOMBRES:
            return d['medidas']
    medidas = np.full((len(clips), len(NOMBRES)), np.nan, np.float32)
    orden = clips.reset_index(drop=True)
    for _, g in progreso(list(orden.groupby('crisis_original', sort=False)), desc='crisis'):
        medidas[g.index] = [medidas_de_tramo(t, a) for t, a in leer_tramos(edf_de[g.file.iloc[0]], g.clip_desde_edf_s, corpus)]
    np.savez(ruta, crisis_id=clips.crisis_id.to_numpy(str), nombres=np.array(NOMBRES), medidas=medidas)
    return medidas
