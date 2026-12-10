"""
Dónde empieza cada clip y de qué clase es: 🟩 ausencia, ⚡ otra crisis, 💤 interictal o 🚫 excluido.

Motivo para cambiar: que cambie la regla para colocar los clips o para decidir su clase.

En sencillo (como cortar una película en escenas de 4 s, empezando una cada 2 s):
    1. inicios(): los clips empiezan cada SALTO_S segundos y duran CLIP_S. Cada segundo cae en dos clips.
    2. etiquetar(): se mira cuánto de cada clip cae dentro de una crisis.
         🟩 ausencia     -> al menos la mitad del clip (2 s) dentro de una 🟩 absz (🔹).
         ⚡ otra crisis  -> si no, al menos la mitad dentro de una crisis de otro tipo (🟥 fnsz (♦️), 🟦 gnsz (🔷)...).
         💤 interictal   -> no toca ninguna franja prohibida (crisis + margen, arranque del filtro).
         🚫 excluido     -> lo demás: bordes de crisis y márgenes. No se usa ni para aprender ni para examinar en
                            clips sueltos (en el examen en continuo, F03.16.TUSZ, sí se recorre todo).
    Un clip que toca un poco una crisis no se da por 💤: sería un 💤 "con trampa".
"""

import numpy as np
import pandas as pd

CLASES = ('ausencia', 'otra_crisis', 'interictal', 'excluido')
ICONO_CLASE_AUSENCIAS = {'ausencia': '🟩', 'otra_crisis': '⚡', 'interictal': '💤', 'excluido': '🚫'}
TOLERANCIA_S = 1e-6


def con_icono_clase(clase):
    """'ausencia' -> '🟩 ausencia' (el icono siempre con el nombre al lado)."""
    return f'{ICONO_CLASE_AUSENCIAS.get(clase, "")} {clase.replace("_", " ")}'.strip()


def inicios(desde_s, hasta_s, clip_s, salto_s):
    """Inicios (s) de los clips completos entre desde_s y hasta_s: desde_s, desde_s + salto, ...

    Ejemplo: inicios(10, 20, 4, 2) -> [10, 12, 14, 16]  (el de 18 acabaría en 22: no cabe)
    """
    if hasta_s - desde_s < clip_s - TOLERANCIA_S:
        return np.zeros(0)
    return np.round(np.arange(desde_s, hasta_s - clip_s + TOLERANCIA_S, salto_s), 3)


def _solape(desde, hasta, a, b):
    """Segundos de cada clip [desde, hasta) dentro del intervalo [a, b)."""
    return np.clip(np.minimum(hasta, b) - np.maximum(desde, a), 0, None)


def etiquetar(desde_s, clip_s, crisis, prohibidas, tipo_ausencia, fraccion):
    """La clase de cada clip de un fichero.

    Parámetros:
        desde_s: inicios de los clips (segundos del fichero). clip_s: duración.
        crisis: las crisis VÁLIDAS del fichero (DataFrame con 'crisis_id', 'label', 'start', 'stop').
        prohibidas: franjas (a, b) donde no puede haber 💤 (dataset/tusz/validacion.zonas_dudosas con el margen):
            las crisis (también las cortas) con su margen y el arranque del filtro.
        tipo_ausencia: 'absz'. fraccion: parte del clip que tiene que caer dentro de la crisis (0,5).
    Devuelve:
        DataFrame (una fila por clip): 'desde_s', 'segundos_ausencia', 'segundos_otra', 'crisis_id', 'tipo', 'clase'.
    """
    desde = np.asarray(desde_s, dtype=float)
    hasta = desde + clip_s
    seg = {'ausencia': np.zeros(len(desde)), 'otra': np.zeros(len(desde))}
    mejor = np.zeros(len(desde))
    crisis_id = np.full(len(desde), None, dtype=object)
    tipo = np.full(len(desde), None, dtype=object)
    for c in crisis.itertuples(index=False):
        s = _solape(desde, hasta, c.start, c.stop)
        seg['ausencia' if c.label == tipo_ausencia else 'otra'] += s
        gana = s > mejor
        mejor = np.where(gana, s, mejor)
        crisis_id[gana], tipo[gana] = c.crisis_id, c.label
    toca = np.zeros(len(desde), dtype=bool)
    for a, b in prohibidas:
        toca |= _solape(desde, hasta, a, b) > TOLERANCIA_S
    minimo = fraccion * clip_s - TOLERANCIA_S
    clase = np.select([seg['ausencia'] >= minimo, seg['otra'] >= minimo, ~toca],
                      ['ausencia', 'otra_crisis', 'interictal'], default='excluido')
    vacia = np.isin(clase, ['interictal', 'excluido'])
    crisis_id[vacia], tipo[vacia] = None, None
    return pd.DataFrame({'desde_s': desde, 'segundos_ausencia': seg['ausencia'].round(3),
                         'segundos_otra': seg['otra'].round(3), 'crisis_id': crisis_id, 'tipo': tipo, 'clase': clase})
