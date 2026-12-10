"""
Añadir los casi crisis al reparto de F02.06.TUSZ como 💤 que ENTRENAN (F03.10.TUSZ).

Motivo para cambiar: que cambie cómo entran los casi crisis en el entrenamiento (su peso, su partición...).

En sencillo: el reparto dice qué clips entrenan y cuánto pesa cada uno. Se le añaden filas nuevas, una por casi crisis:
partición 🔵 train, clase 💤, entrenar = sí, examinar = no, y el peso de la variante. Así todo lo de antes (XGBoost,
la DCRNN, la validación para parar a tiempo) los usa sin cambiar nada.

Ojo con el peso: en F02.06.TUSZ, en cada paciente ⚡ y 💤 pesan lo mismo, y los pacientes sin crisis pesan 0 (no hay con
qué comparar). Los casi crisis van APARTE de esa regla: pesan siempre lo mismo (también los de pacientes sin crisis,
que son justo los que más falsas alarmas daban).
"""

import numpy as np
import pandas as pd

MOTIVO_CASI = 'casi crisis (F03.09.TUSZ)'


def filas_casi(reparto, casi, peso):
    """Las filas nuevas del reparto para los casi crisis, con las mismas columnas que el reparto."""
    pliegue = reparto.drop_duplicates('patient').set_index('patient').pliegue if 'pliegue' in reparto else None
    nuevas = pd.DataFrame({
        'split': 'train', 'patient': casi.patient.to_numpy(), 'session': casi.session.to_numpy(),
        'file': casi.file.to_numpy(), 'id_tramo': ('casi_' + casi.file.astype(str)).to_numpy(),
        'id_clip': casi.id_clip.to_numpy(), 'ruta_clips': casi.ruta_clips.to_numpy(), 'fila': casi.fila.to_numpy(),
        'clip_desde_s': casi.clip_desde_s.to_numpy(), 'segundos_validos': casi.segundos_validos.to_numpy(),
        'pico_uv': casi.pico_uv.to_numpy(), 'clase': 'interictal', 'tipo': 'bckg', 'grupo': 'bckg',
        'entrenar': True, 'usar': False, 'peso_entreno': float(peso),
        'segundos_entreno': casi.segundos_validos.to_numpy(), 'motivo': MOTIVO_CASI, 'casi_crisis': True,
    })
    if pliegue is not None:
        nuevas['pliegue'] = nuevas.patient.map(pliegue).to_numpy()
    return nuevas.reindex(columns=list(dict.fromkeys([*reparto.columns, 'casi_crisis'])))


def reparto_con_casi(reparto, casi, peso):
    """El reparto con los casi crisis añadidos al final (columna 'casi_crisis' = True en las filas nuevas)."""
    base = reparto.assign(casi_crisis=False)
    if casi is None or not len(casi):
        return base
    nuevas = filas_casi(reparto, casi, peso)
    for c in ['entrenar', 'usar']:
        nuevas[c] = nuevas[c].astype(bool)
    return pd.concat([base, nuevas], ignore_index=True)


def peso_relativo(reparto_ampliado):
    """Qué parte del peso de entrenamiento de 🔵 train se llevan los casi crisis (0-1)."""
    e = reparto_ampliado[reparto_ampliado.entrenar & (reparto_ampliado.peso_entreno > 0) & (reparto_ampliado.split == 'train')]
    total = float(e.peso_entreno.sum())
    return float(e.loc[e.casi_crisis.astype(bool), 'peso_entreno'].sum()) / total if total else np.nan
