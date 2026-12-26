"""
Qué clips de 🏥 TUSZ se usan en el preentreno y qué pacientes validan (F03.06).

Motivo para cambiar: que cambie cómo se eligen los clips o la validación.

En sencillo: de 🔵 train se cogen clips al azar (las etiquetas no se usan: da igual que sean ⚡ o 💤), con un tope
por paciente para que los pacientes con muchas horas no manden. Unos pocos PACIENTES enteros se apartan para
validar: así se mide si la red ha aprendido "cómo se mueve el EEG" en personas que no ha visto, no en las suyas.
"""

import numpy as np

from tfm_comun.red.clips.reparto_final import filas_examinar
from tfm_comun.red.preentreno_clips.parametros import FRACCION_VALIDA, MAX_POR_PACIENTE, N_CLIPS, PARTICION


def elegir_clips(reparto, particion=PARTICION, n_clips=N_CLIPS, max_por_paciente=MAX_POR_PACIENTE,
                 fraccion_valida=FRACCION_VALIDA, semilla=0):
    """Los clips del preentreno, cada uno una vez, con 'papel_preentreno' ('aprende' o 'valida') y sus segundos reales.

    Devuelve un DataFrame ordenado por fichero (para leerlo de seguido), con 'peso' 1 y 'segundos' = segundos_validos.
    """
    rng = np.random.default_rng(semilla)
    f = filas_examinar(reparto, split=particion).drop_duplicates('id_clip')
    # 1) Tope por paciente
    f = f.sample(frac=1, random_state=semilla).groupby('patient').head(max_por_paciente)
    # 2) Tope total
    if len(f) > n_clips:
        f = f.sample(n_clips, random_state=semilla)
    # 3) Pacientes de validación
    pacientes = np.array(sorted(f.patient.unique()))
    valida = set(rng.choice(pacientes, max(1, int(round(fraccion_valida * len(pacientes)))), replace=False))
    f = f.assign(papel_preentreno=np.where(f.patient.isin(valida), 'valida', 'aprende'))
    return f.sort_values(['ruta_clips', 'fila']).reset_index(drop=True)
