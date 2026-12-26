"""El sistema nuevo: el minuto entero y, si duda, las crisis anteriores de la sesión (F05.35.TUSZ). Idea de Dani, 2026-12-23.

Motivo para cambiar: que cambie cómo se junta el minuto con las crisis anteriores, o cuándo se pregunta al médico.

Todo se lleva en la "balanza" (focal_o_generalizada.py): positivo = generalizada, negativo = focal, cerca de 0 = duda.
    1. El sistema definitivo (12 s) y la votación del minuto (F05.34), a medias.
    2. Si aún duda, la media de esta crisis y las ANTERIORES de la sesión. Nunca se mira una crisis posterior ni una etiqueta.
Las ausencias no se tocan: las decide su especialista.

    entrenar()          los XGBoost de la votación: los mismos de F05.34, pero guardándolos para usarlos con pacientes nuevos
    votar()             la votación: 'propio' = a cada paciente le contesta quien no lo vio; 'todos' = la media de todos los pliegues
    los_sistemas()      la balanza de cada sistema
    preguntar_si_duda() cifra APARTE, con ayuda: el médico contesta la primera crisis dudosa de cada sesión
"""

import numpy as np
import pandas as pd

from tfm_comun.clasificacion import focal_o_generalizada as FG
from tfm_comun.clasificacion import modelo_paciente as MP
from tfm_comun.clasificacion import tipo_sesion as TS
from tfm_comun.clasificacion import trozos_crisis as TC
from tfm_comun.clasificacion.regla_mejora import CLASES_QUE_DECIDEN

DEFINITIVO, NUEVO = 'sistema definitivo', 'minuto + anteriores si duda'
SOLO_MINUTO, SOLO_ANTERIORES = 'solo el minuto', 'solo anteriores si duda'      # informan: qué aporta cada parte
SISTEMAS = (DEFINITIVO, NUEVO, SOLO_MINUTO, SOLO_ANTERIORES)


def entrenar(clips, medidas, sirve, avisar=None):
    """{pliegue: [un XGBoost por semilla]}: cada pliegue aprende con los trozos de los pacientes de los otros cuatro."""
    es, cfgn, modelos = (clips.clase_tang == 'GN').to_numpy(), clips.clase_tang.isin(CLASES_QUE_DECIDEN).to_numpy(), {}
    for k in sorted(int(v) for v in clips.pliegue.unique()):
        fila, col = np.nonzero(sirve & (cfgn & (clips.pliegue != k).to_numpy())[:, None])
        modelos[k] = []
        for semilla in TC.SEMILLAS:
            modelos[k].append(TC._modelo(semilla).fit(medidas[fila, col], es[fila], sample_weight=TC._pesos(es[fila], 1 / sirve.sum(axis=1)[fila])))
            if avisar:
                avisar()
    return modelos


def _pregunta(lista, medidas):
    return np.mean([m.predict_proba(medidas.reshape(-1, medidas.shape[-1]))[:, 1].reshape(-1, TC.N_TROZOS) for m in lista], axis=0)


def votar(modelos, medidas, sirve, pliegue=None):
    """(balanza de cada clip, balanza de cada trozo). pliegue: el de cada clip ('propio'); si no se da, contestan todos."""
    if pliegue is None:
        p = np.mean([_pregunta(lista, medidas) for lista in modelos.values()], axis=0)
    else:
        p = np.full(sirve.shape, np.nan)
        for k, lista in modelos.items():
            p[pliegue == k] = _pregunta(lista, medidas[pliegue == k])
    por_trozo = np.where(sirve, FG.en_balanza(p), np.nan)
    return np.nanmean(por_trozo, axis=1), por_trozo


def _anteriores_si_duda(lado, notas, clips):
    return np.where(TC.duda(lado), FG.con_sesion(lado, notas, clips), lado)


def los_sistemas(notas, votacion, clips):
    """{sistema: balanza}. notas: las del sistema definitivo. clips: las mismas filas, con patient, session, file, posicion_s y clip_desde_edf_s."""
    ahora = FG.lado_del_sistema(notas)
    minuto = (ahora + votacion) / 2
    return {DEFINITIVO: ahora, NUEVO: _anteriores_si_duda(minuto, notas, clips), SOLO_MINUTO: minuto, SOLO_ANTERIORES: _anteriores_si_duda(ahora, notas, clips)}


def preguntar_si_duda(lado, notas, clips):
    """(balanza, preguntada). El médico (simulado con la etiqueta de TUSZ) contesta la primera crisis dudosa de cada sesión y ese tipo
    se da a las siguientes. Si contesta que es una ausencia, no sirve para las demás y se podrá volver a preguntar.
    Las crisis preguntadas NO se examinan. Solo con el clip del inicio (una fila por crisis)."""
    lado, preguntada = np.array(lado, float), np.zeros(len(notas), bool)
    duda, ausencia, tipo = TC.duda(lado), (notas.prediccion == 'AB').to_numpy(), notas.clase_tang.to_numpy()
    for filas in pd.Series(MP.en_orden(clips)).groupby(TS.nombre_sesion(clips)):
        dicho = None
        for i in filas[1].sort_values().index:
            if ausencia[i]:
                continue
            if dicho is not None:
                lado[i] = 10 * dicho + np.tanh(lado[i])           # manda el médico; la balanza solo desempata
            elif duda[i]:
                preguntada[i] = True
                dicho = {'GN': 1, 'CF': -1}.get(tipo[i])
    return lado, preguntada


def veredicto(d):
    """d: (diferencia, desde, hasta) de la F1 macro en 🟢 eval, frente al sistema definitivo. Escrito antes de abrir."""
    return 'mejora demostrada' if d[1] > 0 else 'sube, sin demostrar' if d[0] > 0 else 'no mejora'
