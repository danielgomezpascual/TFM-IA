"""Las 12 medidas de cómo CAMBIA la crisis desde su inicio (F05.12.TUSZ).

Motivo para cambiar: que cambie cómo se mide la evolución de una crisis.

Lista CERRADA el 2026-12-18, antes de ver ningún resultado. El modelo actual ve 12 segundos: como adivinar una película por
el tráiler. Aquí se miran tres momentos de la misma crisis:
    inicio   el clip de siempre (F05.01)
    mitad    a medio camino entre el inicio y el final
    final    el último clip entero dentro de la crisis, como mucho a TOPE_S de su inicio
Seis preguntas, cada una en dos comparaciones (mitad - inicio y final - inicio):
    1. ¿se extiende a más canales?      2. ¿un lado sigue mandando sobre el otro?   3. ¿los dos lados se acompasan?
    4. ¿crece la fuerza?                5. ¿se acelera o se frena?                  6. ¿sigue en el mismo sitio?
NO se promedian los momentos: una focal que ya se ha extendido parece generalizada, y lo que define el tipo es el inicio.
Por eso se guarda el CAMBIO. No se usa la duración ni el número de clips. Pero hay una pista que no se puede evitar: en las
crisis muy cortas los tres momentos son el mismo clip y el cambio es 0. El notebook lo controla aparte.
"""

import warnings

import numpy as np
import pandas as pd

from tfm_comun.clasificacion.medidas_focal import (NOMBRES as NOMBRES_FOCAL, TOTAL_HZ, _columnas, _correlacion, _fuerza,
                                                   _ritmo_principal, medidas_focal)

TOPE_S = 60                   # no se mira más allá de 60 s desde el inicio
CLIP_S = 12
MOMENTOS = ('inicio', 'mitad', 'final')

PREGUNTAS = {
    'extension': 'se extiende: cambio en la parte de canales cerca del más fuerte',
    'lado': 'un lado manda: cambio en la diferencia entre los dos lados',
    'acompasados': 'se acompasan: cambio en cuánto van a la vez los dos lados',
    'fuerza': 'crece: cambio en la fuerza del canal típico (log10)',
    'ritmo': 'se acelera o se frena: cambio del ritmo principal (Hz)',
    'mismo_sitio': 'sigue en el mismo sitio: parecido del reparto por canales (1 = igual)',
}
MEDIDAS = {f'{p}_{m}': f'{texto} · {m} frente a inicio' for p, texto in PREGUNTAS.items() for m in MOMENTOS[1:]}
NOMBRES = list(MEDIDAS)


def elegir_momentos(crisis, clips):
    """Para cada crisis, sus clips de inicio, mitad y final: {momento: tabla con ruta_clips, fila y desfase_s}, en el orden de crisis.

    Parámetros:
        crisis: filas de F05.01 (crisis_id, duracion_s, desfase_s, ruta_clips, fila). clips: todos los clips de esas crisis.
    """
    columnas = ['ruta_clips', 'fila', 'desfase_s']
    por_crisis = {c: g.sort_values('desfase_s') for c, g in clips.groupby('crisis_id')}
    elegidos = {m: [] for m in MOMENTOS}
    for c in crisis.itertuples(index=False):
        g = por_crisis[c.crisis_id]
        inicio = (c.ruta_clips, c.fila, c.desfase_s)
        dentro = g[(g.desfase_s <= min(c.duracion_s, TOPE_S) - CLIP_S + 1e-6) & (g.desfase_s > c.desfase_s)]
        final = tuple(dentro.iloc[-1][columnas]) if len(dentro) else inicio
        medio = (inicio[2] + final[2]) / 2
        entre = g[(g.desfase_s >= inicio[2] - 1e-6) & (g.desfase_s <= final[2] + 1e-6)]
        mitad = tuple(entre.iloc[(entre.desfase_s - medio).abs().to_numpy().argmin()][columnas]) if len(dentro) else inicio
        for momento, clip in zip(MOMENTOS, (inicio, mitad, final)):
            elegidos[momento].append(clip)
    return {m: pd.DataFrame(v, columns=columnas) for m, v in elegidos.items()}


def _retrato(lfft):
    """Lo que se mira de un momento: extensión, lado, acompasados, fuerza y ritmo del canal típico, y la fuerza de cada canal."""
    m = dict(zip(NOMBRES_FOCAL, medidas_focal(lfft).T))
    with np.errstate(all='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore', category=RuntimeWarning)
        total = np.asarray(lfft, dtype=np.float64)[..., _columnas(TOTAL_HZ)]
        canales = np.nanmean(_fuerza(total), axis=1)                            # (crisis, canales)
        return {'extension': m['canales_cerca_del_fuerte'],
                'lado': np.mean([m['lado_lentas'], m['lado_alfa'], m['lado_rapidas']], axis=0),
                'acompasados': m['lados_acompasados'],
                'fuerza': np.nanmedian(canales, axis=1),
                'ritmo': np.nanmedian(_ritmo_principal(np.nanmean(total, axis=1)), axis=1),
                'canales': canales}


def medidas_evolucion(lfft):
    """Las 12 medidas de cada crisis: array float32 (crisis, 12), en el orden de NOMBRES. lfft: {momento: clips}."""
    retratos = {m: _retrato(lfft[m]) for m in MOMENTOS}
    inicio, salida = retratos['inicio'], []
    for nombre in NOMBRES:
        pregunta, momento = nombre.rsplit('_', 1)
        if pregunta == 'mismo_sitio':
            with np.errstate(all='ignore'), warnings.catch_warnings():
                warnings.simplefilter('ignore', category=RuntimeWarning)
                salida.append(_correlacion(inicio['canales'], retratos[momento]['canales']))
        else:
            salida.append(retratos[momento][pregunta] - inicio[pregunta])
    return np.stack(salida, axis=1).astype(np.float32)
