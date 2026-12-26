"""
De los EDF de un paciente a los minutos con los que aprende o que se examinan.

Motivo para cambiar: que cambie qué minutos se usan de cada paciente o cómo se leen.

Son las reglas de siempre: la calma, a 1 h o más de cualquier crisis; los ⏳, de 35 a 5 minutos antes de una crisis que no tenga otra en los
35 minutos anteriores. Los tiempos van en segundos desde que empieza la primera grabación del paciente.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from tfm_comun.dataset.chbmit.edf import cabecera_edf
from tfm_comun.prediccion.una_hora.lectura import leer_minutos
from tfm_comun.prediccion.una_hora.minutos import minutos_de_calma
from tfm_comun.prediccion.una_hora.parametros import MINUTO_S, NUEVA_H, PICO_PLANO_UV
from tfm_comun.prediccion.umbrales_chbmit import COBERTURA_PREICTAL_MINIMA, SOP_S, SPH_S, UMBRAL_LIDER_S

ARRANQUE_S = 10                        # un ⏳ no puede empezar en los primeros segundos de un EDF: el filtro aún está arrancando
COLUMNAS = ['id_clip', 'file', 'clase', 'crisis_id', 'inicio_edf_s', 'segundos_validos', 't_s']


def minutos_antes_de_crisis(paciente, edfs, crisis):
    """Los minutos ⏳ completos de cada crisis que sirve. Una crisis no sirve si tiene otra poco antes o si casi todo su ⏳ está sin grabar."""
    c = crisis.sort_values('t_inicio_s').reset_index(drop=True)
    desde_la_anterior = c.t_inicio_s - c.t_fin_s.shift()
    filas = []
    for i, una in c[desde_la_anterior.isna() | (desde_la_anterior >= UMBRAL_LIDER_S)].iterrows():
        desde, hasta = una.t_inicio_s - SPH_S - SOP_S, una.t_inicio_s - SPH_S
        suyos = []
        for f in edfs.itertuples():
            a, b = max(desde, f.t_inicio_s), min(hasta, f.t_inicio_s + f.duracion_s)
            suyos += [(f.file, a - f.t_inicio_s + s, a + s) for s in np.arange(0, b - a - MINUTO_S + 1e-6, MINUTO_S) if a - f.t_inicio_s + s >= ARRANQUE_S]
        if len(suyos) * MINUTO_S >= COBERTURA_PREICTAL_MINIMA * SOP_S:
            filas += [{'id_clip': f'{file}_antes_{inicio:.0f}', 'file': file, 'clase': 'preictal', 'crisis_id': f'{paciente}_c{i}', 'inicio_edf_s': inicio,
                       'segundos_validos': float(MINUTO_S), 't_s': t} for file, inicio, t in suyos]
    return pd.DataFrame(filas, columns=COLUMNAS)


def preparar_paciente(paciente, edfs, crisis, ruta_edf_de, agujas_hz=(), progreso=None):
    """(filas, lfft): los minutos ⏳ y de calma de un paciente, leídos de sus EDF y sin los planos.

    edfs: una fila por EDF (file, t_inicio_s, duracion_s). crisis: TODAS sus crisis (t_inicio_s, t_fin_s), también las que no sirven para aprender.
    """
    edfs, crisis = edfs.assign(patient=paciente), crisis.assign(patient=paciente)
    filas = pd.concat([minutos_antes_de_crisis(paciente, edfs, crisis), minutos_de_calma(edfs, crisis, NUEVA_H)[COLUMNAS]], ignore_index=True)
    lfft, picos = leer_minutos(filas, ruta_edf_de, agujas_hz, progreso)
    vale = picos >= PICO_PLANO_UV
    return filas[vale].reset_index(drop=True), lfft[vale]


def leer_edf_entero(ruta_edf, agujas_hz=()):
    """(filas, lfft) de un EDF de principio a fin, minuto a minuto. 'plano' marca los que no tienen señal: a esos no se les pone nota."""
    nombre, duracion = Path(ruta_edf).stem, cabecera_edf(ruta_edf)['duracion_s']
    inicio = MINUTO_S * np.arange(int(duracion // MINUTO_S), dtype=float)
    filas = pd.DataFrame({'id_clip': [f'{nombre}_{s:.0f}' for s in inicio], 'file': nombre, 'inicio_edf_s': inicio, 'segundos_validos': float(MINUTO_S)})
    if filas.empty:
        return filas.assign(plano=False), np.empty((0, MINUTO_S, 16, 40), np.float16)
    lfft, picos = leer_minutos(filas, {nombre: ruta_edf}, agujas_hz)
    return filas.assign(plano=picos < PICO_PLANO_UV), lfft
