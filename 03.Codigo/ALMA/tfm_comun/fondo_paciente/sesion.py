"""Lo normal del paciente SIN empezar de cero en cada fichero (F04.16.TUSZ, 2026-12-17).

Motivo para cambiar: que cambie qué se recuerda de los ficheros anteriores de la misma sesión.

En 🏥 TUSZ una sesión viene partida en varios ficheros. Hasta ahora, en cada fichero se volvía a empezar: el primer
minuto se comparaba con un paciente "medio" y hasta el minuto 10 había poca historia. Es como un médico que cada 10
minutos olvida a quién tiene delante. Aquí se lleva la COLA: los últimos 10 min útiles de los ficheros anteriores.

    fichero 1  ............[cola]
    fichero 2        [cola]+[lo que va de fichero] -> la mediana de los últimos 10 min, como siempre

Solo dentro de la misma SESIÓN y siempre hacia atrás (causal). No se sabe cuánto tiempo pasa entre dos ficheros (TUSZ no
lo da de forma fiable): se declara. Con la cola vacía da exactamente lo mismo que calculo.fondo_causal().
"""

import warnings

import numpy as np

from tfm_comun.fondo_paciente import parametros as PF


def nueva_cola(cola, lfft, ventana_s=60 * PF.MINUTOS_FONDO, descarte_inicio_s=PF.DESCARTE_INICIO_S):
    """La cola para el fichero siguiente: los últimos ventana_s segundos útiles (sin el arranque del filtro)."""
    util = lfft[int(np.ceil(descarte_inicio_s)):]
    return (util if cola is None else np.concatenate([cola, util]))[-int(ventana_s):]


def fondo_con_cola(lfft, cola, ventana_s=60 * PF.MINUTOS_FONDO, paso_s=PF.PASO_FONDO_S, min_historia_s=PF.MIN_HISTORIA_S,
                   descarte_inicio_s=PF.DESCARTE_INICIO_S, submuestreo_s=PF.SUBMUESTREO_S):
    """Como calculo.fondo_causal(), pero con la cola delante. Devuelve (fondos float16 (pasos, canales, 40), historia)."""
    inicio = int(np.ceil(descarte_inicio_s))
    cola = np.empty((0, *lfft.shape[1:]), np.float16) if cola is None else cola
    x = np.concatenate([cola, lfft[inicio:]]).astype(np.float32)
    n, pasos = len(lfft), int(np.ceil(len(lfft) / paso_s))
    fondos, historia = np.full((pasos, *lfft.shape[1:]), np.nan, np.float32), np.zeros(pasos, int)
    for j in range(pasos):
        hasta = len(cola) + max(0, j * paso_s - inicio)             # el segundo j·paso del fichero, contado en x
        desde = max(0, hasta - ventana_s)
        historia[j] = hasta - desde
        if historia[j] < min_historia_s:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', category=RuntimeWarning)          # canales sin señal: todo NaN
            v = x[desde:hasta:submuestreo_s]
            fondos[j] = np.nanmedian(v, axis=0) if np.isnan(v).any() else np.median(v, axis=0)     # lo mismo, más rápido
    return fondos.astype(np.float16), historia
