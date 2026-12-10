"""
Las cifras del detector de ausencias, con las notas de los pliegues (cada paciente examinado por un modelo que no le vio).

Motivo para cambiar: que cambie cómo se mide el detector de ausencias.

En sencillo:
    AUROC                 probabilidad de que un clip 🟩 al azar tenga más nota que un negativo al azar (0,5 = moneda
                          al aire; 1 = perfecto). Se da frente a cada tipo de negativo por separado, porque cada uno
                          responde a una pregunta distinta (ver comparaciones()).
    control del montaje   la misma AUROC, pero comparando solo clips del MISMO montaje. Si cae mucho, el modelo usaba
                          el montaje como atajo (F03.14.TUSZ §10).
    ausencias detectadas  con el umbral que deja pasar solo el 5 % del 💤 de los mismos pacientes, qué parte de las
                          ausencias tiene al menos un clip por encima. Sirve para comparar dos detectores en igualdad.
El intervalo de confianza sortea PACIENTES (deteccion/metricas.intervalo_auc), no clips.
"""

import numpy as np
import pandas as pd

from tfm_comun.deteccion.metricas import auc, intervalo_auc
from tfm_comun.deteccion.parametros import NIVEL_INTERVALO, SEMILLA_DETECCION, VECES_INTERVALO


def comparaciones(notas):
    """{nombre: (qué responde, máscara de los clips que entran)}. Los positivos son siempre los 🟩 ausencia."""
    aus = notas.clase.eq('ausencia')
    return {
        'frente a todos': ('¿separa la ausencia de todo lo demás?',
                           aus | notas.clase.isin(['interictal', 'otra_crisis'])),
        'frente a su 💤': ('¿y de la señal normal de la MISMA persona? (la identidad no ayuda)',
                          aus | (notas.clase.eq('interictal') & notas.tiene_ausencias)),
        'frente a otras crisis': ('¿distingue una ausencia de otra crisis?', aus | notas.clase.eq('otra_crisis')),
        'frente al 💤 de los demás': ('¿y de la señal normal de otras personas?',
                                     aus | (notas.clase.eq('interictal') & ~notas.tiene_ausencias)),
    }


def tabla_auroc(notas, columna_nota='nota', con_intervalo=True):
    """Una fila por comparación: qué responde, clips de cada lado, AUROC y su intervalo (sorteando pacientes)."""
    filas = []
    for nombre, (pregunta, mascara) in comparaciones(notas).items():
        d = notas[mascara].assign(nota=notas.loc[mascara, columna_nota])
        y = d.clase.eq('ausencia')
        inf, sup = intervalo_auc(d, clase_positiva='ausencia') if con_intervalo else (np.nan, np.nan)
        filas.append({'comparación': nombre, 'qué responde': pregunta, 'clips 🟩': int(y.sum()),
                      'clips negativos': int((~y).sum()), 'AUROC': auc(d.nota, y), 'AUROC inf': inf, 'AUROC sup': sup})
    return pd.DataFrame(filas).set_index('comparación')


def auroc_mismo_montaje(notas, columna_nota='nota'):
    """AUROC frente a todos, pero solo dentro de cada montaje (media pesada por los clips 🟩 de cada uno).

    Devuelve: (auroc, tabla): la cifra conjunta y una fila por montaje con sus clips y su AUROC.
    """
    usar = notas[notas.clase.isin(['ausencia', 'interictal', 'otra_crisis'])]
    filas = []
    for montaje, d in usar.groupby('montage'):
        y = d.clase.eq('ausencia')
        filas.append({'montaje': montaje, 'clips 🟩': int(y.sum()), 'clips negativos': int((~y).sum()),
                      'AUROC': auc(d[columna_nota], y)})
    tabla = pd.DataFrame(filas).set_index('montaje')
    validas = tabla[tabla['clips 🟩'] > 0].dropna(subset=['AUROC'])
    conjunta = float(np.average(validas.AUROC, weights=validas['clips 🟩'])) if len(validas) else np.nan
    return conjunta, tabla


def umbral_especificidad(notas_negativas, especificidad):
    """La nota por encima de la cual queda solo el (1 − especificidad) de los negativos."""
    return float(np.quantile(np.asarray(notas_negativas, dtype=float), especificidad))


def detectadas(notas_ausencia, umbral, columna_nota='nota'):
    """Por ausencia (crisis_id): su nota más alta y si pasa del umbral. notas_ausencia: clips de las ausencias."""
    t = notas_ausencia.groupby('crisis_id').agg(patient=('patient', 'first'), nota_max=(columna_nota, 'max'))
    t['detectada'] = t.nota_max >= umbral
    return t


def por_paciente(notas, umbral, columna_nota='nota'):
    """Una fila por paciente con ausencias: ausencias, clips, AUROC frente a su 💤 y ausencias detectadas."""
    filas = {}
    det = detectadas(notas[notas.clase.eq('ausencia')], umbral, columna_nota)
    for paciente, d in notas[notas.tiene_ausencias & notas.clase.isin(['ausencia', 'interictal'])].groupby('patient'):
        y = d.clase.eq('ausencia')
        if not y.any():
            continue
        dp = det[det.patient == paciente]
        filas[paciente] = {'split': d.split.iat[0], 'pliegue': d.pliegue.iat[0], 'ausencias': len(dp),
                           'clips 🟩': int(y.sum()), 'clips 💤': int((~y).sum()),
                           'AUROC frente a su 💤': auc(d[columna_nota], y), 'detectadas': int(dp.detectada.sum())}
    t = pd.DataFrame(filas).T
    t = t.astype({'pliegue': int, 'ausencias': int, 'clips 🟩': int, 'clips 💤': int, 'detectadas': int,
                  'AUROC frente a su 💤': float})
    t['% detectadas'] = 100 * t.detectadas / t.ausencias
    t.index.name = 'patient'
    return t


def comparar_detectadas(a, b, nombre_a, nombre_b, veces=VECES_INTERVALO, nivel=NIVEL_INTERVALO,
                        semilla=SEMILLA_DETECCION):
    """Dos detectores sobre las MISMAS ausencias (tablas de detectadas()): cuántas detecta cada uno, cuántas solo uno y
    el intervalo de la diferencia (b − a, en puntos de %), sorteando pacientes.

    Veredicto: 'mejor' si el intervalo queda entero por encima de 0, 'peor' si por debajo, 'empate' si lo cruza.
    """
    j = a[['patient', 'detectada']].join(b[['detectada']], lsuffix=f'_{nombre_a}', rsuffix=f'_{nombre_b}', how='inner')
    da, db = j[f'detectada_{nombre_a}'].to_numpy(bool), j[f'detectada_{nombre_b}'].to_numpy(bool)
    rng = np.random.default_rng(semilla)
    grupos = list(j.groupby('patient').indices.values())
    dif = []
    for _ in range(veces):
        pos = np.concatenate([grupos[i] for i in rng.integers(0, len(grupos), len(grupos))])
        dif.append(100 * (db[pos].mean() - da[pos].mean()))
    cola = (1 - nivel) / 2 * 100
    inf, sup = np.percentile(dif, [cola, 100 - cola])
    return {'ausencias': len(j), f'% {nombre_a}': 100 * da.mean(), f'% {nombre_b}': 100 * db.mean(),
            'diferencia (puntos)': 100 * (db.mean() - da.mean()), 'dif inf': inf, 'dif sup': sup,
            f'solo {nombre_a}': int((da & ~db).sum()), f'solo {nombre_b}': int((db & ~da).sum()),
            'veredicto': 'mejor' if inf > 0 else ('peor' if sup < 0 else 'empate')}
