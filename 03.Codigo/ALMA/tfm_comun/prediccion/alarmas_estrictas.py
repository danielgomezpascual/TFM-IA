"""
Alarmas MÁS EXIGENTES y ABSTENCIÓN por niño (F03.11.CHB), para bajar las falsas alarmas sin mirar el examen.

Motivo para cambiar: que cambien las formas nuevas, sus valores o la regla de abstención (siempre ANTES de mirar).

Imágenes: fase_03_prediccion/chbmit/img/alarma_persistente.png y abstencion_por_nino.png

1. FORMAS NUEVAS, que se añaden al menú A-D de F03.03.CHB (formas_alarma.py). Todas fijadas antes de mirar:
       E · persistente            -> pita si al menos 3 de los últimos 5 minutos tienen nota ≥ 0,5 ("firing power")
       F · persistente + propio   -> igual, pero con el umbral propio del niño (percentil 95 de su calma, ≥ 0,5)
       G · suavizada + estricta   -> media de 10 min ≥ percentil 99 de su calma (≥ 0,5): solo 1 de cada 100 minutos
                                     de calma del estudio lo pasa
   Por qué: un minuto suelto alto (ruido) no basta; hace falta que la nota SE MANTENGA alta, como antes de una crisis.
   Se usan 5 minutos porque la calma del estudio va en piezas de 5 min (F02.03.CHB): con más, no se podría medir.
   Cada ronda elige su forma entre las 7 con la misma regla de siempre (ganancia en las minirrondas del estudio).

2. ABSTENCIÓN: si en las minirrondas del estudio la AUC de prueba es menor que UMBRAL_ACEPTAR (0,6), en esa ronda
   el sistema NO da alarmas ("con este niño no sé"). Así el modelo no molesta a un niño con el que no ha demostrado
   funcionar. En el resultado con TODOS los niños, sus crisis cuentan como no avisadas (honesto); también se da el
   resultado solo con las rondas aceptadas (lo comparable con los artículos que eligen a los pacientes).
"""

import numpy as np
import pandas as pd

from tfm_comun.prediccion.alarmas import alarmas, en_aviso, resumen_ronda, suavizar_causal
from tfm_comun.prediccion.azar_prediccion import COBERTURA_VENTANA, auc_ninos, techo_auc_azar
from tfm_comun.prediccion.chuleta import auc
from tfm_comun.prediccion.eleccion_alarma import (FORMA_POR_DEFECTO, MIN_CRISIS_ELEGIR, PIEZA_CALMA_S,
                                                  resumen_ninos_con_azar)
from tfm_comun.prediccion.umbrales_chbmit import SOP_S, SUAVIZADO_CAUSAL_S, UMBRAL_ALARMA

CLAVE = ['esquema', 'patient', 'ronda']
SUAVE_LARGO_S = 10 * 60

# Todas las formas con la misma descripción: suavizado, umbral (fijo o percentil propio) y persistencia (k de W s)
FORMAS_TODAS = {
    'A': {'nombre': 'actual', 'suavizado_s': SUAVIZADO_CAUSAL_S, 'umbral': ('fijo', UMBRAL_ALARMA), 'persistencia': None},
    'B': {'nombre': 'suavizada (10 min)', 'suavizado_s': SUAVE_LARGO_S, 'umbral': ('fijo', UMBRAL_ALARMA), 'persistencia': None},
    'C': {'nombre': 'umbral propio', 'suavizado_s': SUAVIZADO_CAUSAL_S, 'umbral': ('propio', 95), 'persistencia': None},
    'D': {'nombre': 'suavizada + umbral propio', 'suavizado_s': SUAVE_LARGO_S, 'umbral': ('propio', 95), 'persistencia': None},
    'E': {'nombre': 'persistente (3 de 5 min)', 'suavizado_s': SUAVIZADO_CAUSAL_S, 'umbral': ('fijo', UMBRAL_ALARMA), 'persistencia': (3, 5 * 60)},
    'F': {'nombre': 'persistente + umbral propio', 'suavizado_s': SUAVIZADO_CAUSAL_S, 'umbral': ('propio', 95), 'persistencia': (3, 5 * 60)},
    'G': {'nombre': 'suavizada + umbral estricto (p99)', 'suavizado_s': SUAVE_LARGO_S, 'umbral': ('propio', 99), 'persistencia': None},
}
FORMAS_ORIGINALES = ('A', 'B', 'C', 'D')
FORMAS_AMPLIADAS = tuple(FORMAS_TODAS)
ORDEN_DESEMPATE = ['B', 'A', 'C', 'D', 'E', 'F', 'G']
UMBRAL_ACEPTAR = 0.6


def nombre_forma(f):
    return f'{f} · {FORMAS_TODAS[f]["nombre"]}'


# ---------- La señal de alarma de una forma ----------

def _suma_causal(fin_s, x, ventana_s):
    """Suma de x en los clips acabados en los últimos ventana_s (solo pasado). fin_s ordenado."""
    fin_s, x = np.asarray(fin_s, dtype=float), np.asarray(x, dtype=float)
    acumulada = np.concatenate([[0.0], np.cumsum(x)])
    desde = np.searchsorted(fin_s, fin_s - ventana_s, side='right')
    return acumulada[np.arange(len(fin_s)) + 1] - acumulada[desde]


def base(fin_s, nota, forma):
    """La nota sobre la que se aplica el umbral: suavizada (con el suavizado de la forma)."""
    return suavizar_causal(fin_s, nota, FORMAS_TODAS[forma]['suavizado_s'])


def senal(fin_s, nota, forma, u):
    """(señal, umbral de la señal): sin persistencia, la nota suavizada y u; con ella, minutos ≥ u en la ventana y k."""
    f = FORMAS_TODAS[forma]
    b = base(fin_s, nota, forma)
    if f['persistencia'] is None:
        return b, u
    k, ventana = f['persistencia']
    return _suma_causal(fin_s, b >= u, ventana), k


def umbral_de(calma, forma, clase_positiva='preictal'):
    """El umbral base de la forma: fijo, o el percentil de la calma dada (pieza a pieza), nunca por debajo de 0,5."""
    tipo, valor = FORMAS_TODAS[forma]['umbral']
    if tipo == 'fijo':
        return float(valor)
    partes = []
    for _, p in calma.groupby('pieza' if 'pieza' in calma else 'id_tramo'):
        p = p.assign(fin_s=p.t_s + p.segundos).sort_values('fin_s')
        partes.append(base(p.fin_s.to_numpy(), p.nota.to_numpy(), forma))
    v = np.concatenate(partes) if partes else np.array([])
    v = v[~np.isnan(v)]
    return float(max(UMBRAL_ALARMA, np.percentile(v, valor))) if len(v) else UMBRAL_ALARMA


def _suena(d, forma, u):
    d = d.assign(fin_s=d.t_s + d.segundos).sort_values('fin_s')
    fin = d.fin_s.to_numpy()
    s, umbral_senal = senal(fin, d.nota.to_numpy(), forma, u)
    return bool(alarmas(fin, s, umbral_senal).any())


# ---------- Elegir la forma con las minirrondas (como eleccion_alarma.py, con las 7 formas) ----------

def medir_forma(internas, forma, clase_positiva='preictal'):
    """Sensibilidad, p_azar (30 min), ganancia y umbral para el examen de una forma en las minirrondas de UNA ronda."""
    avisadas, piezas, suenan = 0, 0, 0
    pliegues = sorted(internas.pliegue_interno.unique())
    for k in pliegues:
        dentro, fuera = internas[internas.pliegue_interno == k], internas[internas.pliegue_interno != k]
        u = umbral_de(fuera[fuera.clase != clase_positiva], forma, clase_positiva)
        pre = dentro[dentro.clase == clase_positiva]
        if len(pre):
            avisadas += _suena(pre, forma, u)
        for _, p in dentro[dentro.clase != clase_positiva].groupby('pieza'):
            piezas += 1
            suenan += _suena(p, forma, u)
    p5 = suenan / piezas if piezas else np.nan
    p30 = 1 - (1 - p5) ** (SOP_S / PIEZA_CALMA_S) if piezas else np.nan
    sens = avisadas / len(pliegues) if pliegues else np.nan
    return {'sensibilidad': sens, 'p_azar': p30, 'ganancia': sens - p30,
            'umbral': umbral_de(internas[internas.clase != clase_positiva], forma, clase_positiva)}


def elegir_formas(internas, formas=FORMAS_AMPLIADAS, clase_positiva='preictal', progreso=None):
    """Una fila por ronda: lo medido con cada forma, la elegida, y la AUC de prueba (para la abstención)."""
    filas = []
    grupos = list(internas.groupby(CLAVE))
    for clave, g in (grupos if progreso is None else progreso(grupos)):
        fila = dict(zip(CLAVE, clave), crisis_estudio=g[g.clase == clase_positiva].pliegue_interno.nunique(),
                    auc_prueba=auc(g.nota, g.clase == clase_positiva))
        for forma in formas:
            for c, v in medir_forma(g, forma, clase_positiva).items():
                fila[f'{c}_{forma}'] = v
        if fila['crisis_estudio'] < MIN_CRISIS_ELEGIR:
            fila['elegida'] = FORMA_POR_DEFECTO
        else:
            orden = [f for f in ORDEN_DESEMPATE if f in formas]
            fila['elegida'] = max(orden, key=lambda f: (np.nan_to_num(fila[f'ganancia_{f}'], nan=-9), -orden.index(f)))
        filas.append(fila)
    return pd.DataFrame(filas)


def decidir_abstencion(eleccion, umbral=UMBRAL_ACEPTAR):
    """Añade 'acepta': la ronda da alarmas solo si su AUC de prueba (estudio) llega a `umbral`."""
    return eleccion.assign(acepta=eleccion.auc_prueba.fillna(0) >= umbral)


# ---------- El examen con la forma elegida de cada ronda ----------

def _ventanas(calma_ronda, forma, u, sop_s=SOP_S, cobertura=COBERTURA_VENTANA):
    """Ventanas de calma de 30 min (en frío) y en cuántas suena, como azar_prediccion.ventanas_calma()."""
    suenan = total = 0
    for _, d in calma_ronda.groupby('id_tramo'):
        d = d.assign(fin_s=d.t_s + d.segundos).sort_values('fin_s')
        fin, inicio, seg = d.fin_s.to_numpy(), d.t_s.to_numpy(), d.segundos.to_numpy()
        s, us = senal(fin, d.nota.to_numpy(), forma, u)
        for i in range(len(fin)):
            dentro = (fin > inicio[i]) & (fin <= inicio[i] + sop_s)
            if seg[dentro].sum() < cobertura * sop_s:
                continue
            total += 1
            suenan += bool(alarmas(fin[dentro], s[dentro], us).any())
    return suenan, total


def examinar(notas, eleccion, abstencion=False, clase_positiva='preictal', progreso=None):
    """Aplica en el examen la forma elegida de cada ronda. Con abstencion=True, las rondas no aceptadas no pitan.

    Devuelve (por_ronda, ventanas): lo que necesita eleccion_alarma.resumen_ninos_con_azar().
    """
    filas, vent = [], []
    e = eleccion.set_index(CLAVE)
    grupos = list(notas.groupby(CLAVE))
    for clave, g in (grupos if progreso is None else progreso(grupos)):
        forma, u = e.loc[clave, 'elegida'], e.loc[clave, f'umbral_{e.loc[clave, "elegida"]}']
        callada = abstencion and not e.loc[clave, 'acepta']
        r = g.assign(fin_s=g.t_s + g.segundos).sort_values('fin_s').reset_index(drop=True)
        s, us = senal(r.fin_s.to_numpy(), r.nota.to_numpy(), forma, u)
        r['suena'] = np.zeros(len(r), bool) if callada else alarmas(r.fin_s.to_numpy(), s, us)
        r['en_aviso'] = en_aviso(r.fin_s, r.suena)
        filas.append({**dict(zip(CLAVE, clave)), 'forma': forma, 'callada': callada, **resumen_ronda(r, clase_positiva)})
        suenan, total = (0, 0) if callada else _ventanas(g[g.clase != clase_positiva], forma, u)
        if callada:   # sin alarmas no suena nunca: todas sus ventanas cuentan como "no suena"
            _, total = _ventanas(g[g.clase != clase_positiva], 'A', np.inf)
        vent.append({**dict(zip(CLAVE, clave)), 'suenan': suenan, 'ventanas': total})
    return pd.DataFrame(filas), pd.DataFrame(vent)


def resultado(notas, eleccion, abstencion=False, solo_aceptadas=False, clase_positiva='preictal', progreso=None):
    """Tabla por niño (veredicto incluido). solo_aceptadas=True: solo las rondas aceptadas (como elegir pacientes)."""
    if solo_aceptadas:
        ok = eleccion.loc[eleccion.acepta, CLAVE]
        notas = notas.merge(ok, on=CLAVE)
        eleccion = eleccion.merge(ok, on=CLAVE)
    por_ronda, ventanas = examinar(notas, eleccion, abstencion, clase_positiva, progreso)
    auc_tabla = auc_ninos(notas, clase_positiva)
    auc_tabla['techo_azar'] = techo_auc_azar(notas, clase_positiva)[0]
    ninos = resumen_ninos_con_azar(por_ronda, ventanas, auc_tabla)
    return ninos, por_ronda
