"""
Las medidas de sincronía de cada minuto.

Motivo para cambiar: que cambie cómo se mide si dos canales van acompasados.

En sencillo: se parte el minuto en trozos de 2 s (4 s para las ondas lentas) y en cada uno se mira, ritmo a ritmo, si las dos ondas van a la vez (coherencia) o si una va siempre
algo por delante (desfase). Un coro acompasado repite la misma relación en todos los trozos; si cada uno va a su aire, la relación cambia y se anula.

Dos trampas evitadas:
    - Dos canales que comparten electrodo (FP1-F7 y F7-T3) se parecen siempre: esas parejas no se miran.
    - Con pocos trozos, la sincronía sale alta por casualidad. Las dos medidas llevan la corrección por número de trozos, porque
      los minutos partidos solo están en los ⏳.
"""

import itertools
import warnings

import numpy as np

from tfm_comun.dataset.canales import CANALES_BIPOLARES_COMUNES
from tfm_comun.prediccion.sincronia import parametros as P


def parejas():
    """{grupo: [(canal, canal), ...]} sin las parejas que comparten un electrodo."""
    electrodos = [set(c.split('-')) for c in CANALES_BIPOLARES_COMUNES]
    salida = {g: [] for g in P.GRUPOS}
    for a, b in itertools.combinations(range(len(electrodos)), 2):
        if electrodos[a] & electrodos[b]:
            continue
        izq_a, izq_b = a in P.IZQUIERDA, b in P.IZQUIERDA
        grupo = ('izquierdo' if izq_a else 'derecho') if izq_a == izq_b else 'espejo' if P.ESPEJO.get(a, P.ESPEJO.get(b)) in (a, b) else 'cruzadas'
        salida[grupo].append((a, b))
    return salida


def nombres():
    """El nombre de las 40 medidas, en su orden: 'coherencia_delta_izquierdo', ..."""
    return [f'{t}_{b}_{g}' for t in P.TIPOS for b in P.BANDAS_HZ for g in P.GRUPOS]


_PAREJAS = parejas()
_A, _B = (np.array([p[i] for g in P.GRUPOS for p in _PAREJAS[g]]) for i in (0, 1))
_GRUPO = np.repeat(np.arange(len(P.GRUPOS)), [len(_PAREJAS[g]) for g in P.GRUPOS])


def _por_trozos(onda, segundos, trozo_s):
    """(Hz, coherencia, desfase) de cada pareja (filas) y frecuencia (columnas), con el minuto partido en trozos de `trozo_s` segundos."""
    largo = P.FS_HZ * trozo_s
    n = int(segundos * P.FS_HZ + 1e-6) // largo
    x = np.asarray(onda[:, :n * largo], np.float32).reshape(onda.shape[0], n, largo)
    x = (x - x.mean(axis=2, keepdims=True)) * np.hanning(largo).astype(np.float32)
    hz = np.fft.rfftfreq(largo, 1 / P.FS_HZ)
    sirve = (hz >= 1) & (hz < 40.5)
    f = np.fft.rfft(x, axis=2)[:, :, sirve]                                          # (canales, trozos, Hz)
    potencia = (np.abs(f) ** 2).sum(axis=1)                                          # (canales, Hz)
    cruce = f[_A] * np.conj(f[_B])                                                   # (parejas, trozos, Hz)
    # 1) Coherencia: de 0 a 1, menos lo que saldría por casualidad con n trozos
    coherencia = np.abs(cruce.sum(axis=1)) ** 2 / (potencia[_A] * potencia[_B])
    coherencia = (n * coherencia - 1) / (n - 1)
    # 2) Desfase estable (wPLI al cuadrado, sin sesgo: Vinck et al. 2011)
    im = cruce.imag
    cuadrados = (im ** 2).sum(axis=1)
    desfase = (im.sum(axis=1) ** 2 - cuadrados) / (np.abs(im).sum(axis=1) ** 2 - cuadrados)
    return hz[sirve], coherencia, desfase


def sincronia_de_un_minuto(onda, segundos):
    """Las 40 medidas de un minuto. onda: (16 canales, muestras) en µV. segundos: cuántos hay de verdad (el resto es relleno)."""
    if segundos < P.MIN_SEGUNDOS:
        return np.full(len(nombres()), np.nan, np.float32)
    with np.errstate(all='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)                              # un canal plano da NaN, sin avisar
        medido = {t: _por_trozos(onda, segundos, t) for t in set(P.TROZO_S.values())}
        salida = []
        for tipo in range(1, 1 + len(P.TIPOS)):                                      # 1 = coherencia, 2 = desfase
            for banda, (desde, hasta) in P.BANDAS_HZ.items():
                hz, m = medido[P.TROZO_S[banda]][0], medido[P.TROZO_S[banda]][tipo]
                m = m[:, (hz >= desde) & (hz < hasta)]
                salida += [np.nanmean(m[_GRUPO == g]) for g in range(len(P.GRUPOS))]  # la media de cada grupo de parejas
    return np.array(salida, np.float32)


def sincronia_de_un_nino(ruta_npy, segundos, progreso=None):
    """(minutos, 40) de la onda guardada en F03.22.CHB. segundos: los de cada minuto, en el orden del .npy."""
    onda = np.load(ruta_npy, mmap_mode='r')                                          # (minutos, 16 canales, 12.000 muestras)
    assert len(onda) == len(segundos), f'{ruta_npy.name}: {len(onda)} minutos guardados y {len(segundos)} esperados'
    filas = range(len(onda))
    return np.stack([sincronia_de_un_minuto(np.asarray(onda[i]), segundos[i]) for i in (filas if progreso is None else progreso(filas, desc='minutos', leave=False))])
