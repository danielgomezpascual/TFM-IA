"""Las cifras que deciden en la Fase 5 (desde el 2026-12-18): cómo de bien se separan las focales (CF) de las generalizadas (GN).

Motivo para cambiar: que cambie cómo se mide la separación entre focales y generalizadas.

En sencillo:
    media F1 CF-GN     la media de la F1 de las dos clases. Es la cifra que decide (regla_mejora.py).
    AUC CF-GN          solo con crisis CF y GN: si se coge una de cada, ¿con qué frecuencia el modelo da más "cara de
                       generalizada" a la generalizada? 1 = siempre, 0,5 = a cara o cruz.
    por tipo de paciente   lo mismo, separando los pacientes que solo tienen una de las dos clases y los que tienen las
                       dos. Si solo funciona en los primeros, el modelo puede estar reconociendo al PACIENTE, no la crisis.
Los intervalos sortean pacientes (no crisis), como en metricas.py.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

from tfm_comun.clasificacion.regla_mejora import CLASES_QUE_DECIDEN

UN_TIPO, DOS_TIPOS = 'solo una de las dos', 'con las dos (CF y GN)'
MIN_CRISIS_DENTRO = 3          # para la AUC dentro de un paciente: al menos 3 crisis de cada clase


def media_f1(notas):
    """Media de la F1 de CF y de GN. Las ausencias cuentan si se confunden con ellas."""
    return float(f1_score(notas.clase_tang, notas.prediccion, labels=list(CLASES_QUE_DECIDEN), average='macro', zero_division=0))


def auc_cf_gn(notas):
    """AUC de GN frente a CF (solo esas crisis). NaN si falta una de las dos clases."""
    n = notas[notas.clase_tang.isin(CLASES_QUE_DECIDEN)]
    es_gn = (n.clase_tang == 'GN').to_numpy()
    if es_gn.all() or not es_gn.any():
        return np.nan
    return float(roc_auc_score(es_gn, (n.prob_GN / (n.prob_GN + n.prob_CF)).to_numpy()))


def con_intervalo(notas, cifra, veces=1000, nivel=0.95, semilla=42):
    """(valor, desde, hasta) de una cifra (una función de las notas), sorteando pacientes con reemplazo."""
    rng = np.random.default_rng(semilla)
    notas = notas.reset_index(drop=True)
    filas = notas.groupby('patient').indices
    pacientes = np.array(list(filas))
    valores = [cifra(notas.iloc[np.concatenate([filas[p] for p in rng.choice(pacientes, len(pacientes))])])
               for _ in range(veces)]
    cola = (1 - nivel) / 2
    return cifra(notas), float(np.nanquantile(valores, cola)), float(np.nanquantile(valores, 1 - cola))


def tipo_de_paciente(notas):
    """Para cada fila: si su paciente tiene crisis CF y GN (DOS_TIPOS) o solo una de las dos (UN_TIPO)."""
    n = notas[notas.clase_tang.isin(CLASES_QUE_DECIDEN)]
    dos = n.groupby('patient').clase_tang.nunique() > 1
    return notas.patient.map(dos).fillna(False).astype(bool).map({True: DOS_TIPOS, False: UN_TIPO})


def por_tipo_de_paciente(notas, veces=1000, nivel=0.95, semilla=42):
    """Tabla: crisis CF y GN, pacientes, aciertos de cada clase y AUC con su intervalo, por tipo de paciente."""
    n = notas[notas.clase_tang.isin(CLASES_QUE_DECIDEN)]
    filas = {}
    for grupo, g in n.groupby(tipo_de_paciente(n)):
        valor, desde, hasta = con_intervalo(g, auc_cf_gn, veces, nivel, semilla)
        aciertos = 100 * g.groupby('clase_tang').acierto.mean()
        filas[grupo] = {'crisis': len(g), 'pacientes': g.patient.nunique(), '% aciertos CF': aciertos.get('CF', np.nan),
                        '% aciertos GN': aciertos.get('GN', np.nan), 'AUC CF-GN': valor, 'desde': desde, 'hasta': hasta}
    return pd.DataFrame.from_dict(filas, orient='index').reindex([UN_TIPO, DOS_TIPOS])


def auc_dentro_del_paciente(notas):
    """(media, pacientes): la AUC CF-GN calculada DENTRO de cada paciente con bastantes crisis de las dos clases.

    Es la prueba más dura: aquí reconocer al paciente no ayuda, porque todas las crisis son suyas.
    """
    n = notas[notas.clase_tang.isin(CLASES_QUE_DECIDEN)]
    valores = [auc_cf_gn(g) for _, g in n.groupby('patient')
               if (g.clase_tang == 'CF').sum() >= MIN_CRISIS_DENTRO and (g.clase_tang == 'GN').sum() >= MIN_CRISIS_DENTRO]
    return (float(np.mean(valores)) if valores else np.nan), len(valores)
