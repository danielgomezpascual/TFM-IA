"""
Comparar dos detectores con los MISMOS clips (p. ej. XGBoost de F03.02.TUSZ frente a la GRU de F03.03.TUSZ).

Motivo para cambiar: que cambie cómo se decide si un modelo es mejor que otro.

En sencillo: los dos modelos han examinado exactamente los mismos clips. Se mira la diferencia de AUC y cuánto
cambiaría con otros pacientes parecidos: se sortean PACIENTES con reemplazo y, en cada sorteo, se calcula la AUC de los
dos con esos mismos pacientes. Si en (casi) todos los sorteos gana el mismo, la mejora es de verdad; si unas veces
gana uno y otras el otro, es un empate. Es la comparación "por parejas": el mismo examen para los dos.
"""

import numpy as np
import pandas as pd

from tfm_comun.deteccion.metricas import auc
from tfm_comun.deteccion.parametros import NIVEL_INTERVALO, SEMILLA_DETECCION, VECES_INTERVALO


def juntar_notas(notas_a, notas_b, nombre_a, nombre_b):
    """Una tabla con las dos notas de cada clip (solo los clips que tienen los dos): columnas nota_<a>, nota_<b>."""
    a = notas_a[['id_clip', 'patient', 'clase', 'tipo', 'crisis_id', 'nota']].rename(columns={'nota': f'nota_{nombre_a}'})
    b = notas_b[['id_clip', 'nota']].rename(columns={'nota': f'nota_{nombre_b}'})
    return a.merge(b, on='id_clip', how='inner')


def comparar_pareado(juntas, nombre_a, nombre_b, veces=VECES_INTERVALO, nivel=NIVEL_INTERVALO,
                     semilla=SEMILLA_DETECCION, clase_positiva='ictal'):
    """AUC de los dos, la diferencia (b − a), su intervalo y en qué parte de los sorteos gana b.

    Veredicto: 'mejor' si el intervalo de la diferencia queda entero por encima de 0, 'peor' si queda por debajo y
    'empate' si lo cruza.
    """
    y = (juntas.clase == clase_positiva).to_numpy()
    na, nb = juntas[f'nota_{nombre_a}'].to_numpy(float), juntas[f'nota_{nombre_b}'].to_numpy(float)
    auc_a, auc_b = auc(na, y), auc(nb, y)
    rng = np.random.default_rng(semilla)
    grupos = list(juntas.groupby('patient').indices.values())
    diferencias = []
    for _ in range(veces):
        pos = np.concatenate([grupos[i] for i in rng.integers(0, len(grupos), len(grupos))])
        diferencias.append(auc(nb[pos], y[pos]) - auc(na[pos], y[pos]))
    diferencias = np.array(diferencias, dtype=float)
    cola = (1 - nivel) / 2 * 100
    inf, sup = np.nanpercentile(diferencias, [cola, 100 - cola])
    veredicto = 'mejor' if inf > 0 else ('peor' if sup < 0 else 'empate')
    return {f'AUC {nombre_a}': auc_a, f'AUC {nombre_b}': auc_b, 'diferencia': auc_b - auc_a,
            'dif inf': inf, 'dif sup': sup, f'% sorteos que gana {nombre_b}': 100 * float(np.nanmean(diferencias > 0)),
            'veredicto': veredicto}


def mezcla_rangos(juntas, nombre_a, nombre_b):
    """La mezcla a partes iguales de dos modelos: la media de sus RANGOS (0-1), para que ninguno pese más por la escala
    de sus notas. Regla fija, sin ajustar con ningún examen."""
    ra = juntas[f'nota_{nombre_a}'].rank(pct=True)
    rb = juntas[f'nota_{nombre_b}'].rank(pct=True)
    return ((ra + rb) / 2).to_numpy(np.float32)


def por_paciente_pareado(juntas, nombre_a, nombre_b, clase_positiva='ictal'):
    """Una fila por paciente con las dos clases: AUC de cada modelo dentro del paciente y quién gana."""
    filas = {}
    for paciente, d in juntas.groupby('patient'):
        y = (d.clase == clase_positiva).to_numpy()
        if y.all() or not y.any():
            continue
        filas[paciente] = {'crisis': d.loc[y, 'crisis_id'].nunique(), f'AUC {nombre_a}': auc(d[f'nota_{nombre_a}'], y),
                           f'AUC {nombre_b}': auc(d[f'nota_{nombre_b}'], y)}
    t = pd.DataFrame(filas).T.astype(float).astype({'crisis': int})
    t['gana'] = np.where(t[f'AUC {nombre_b}'] > t[f'AUC {nombre_a}'], nombre_b, nombre_a)
    return t
