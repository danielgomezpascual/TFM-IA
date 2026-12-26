"""Copias debilitadas de las crisis, solo al entrenar: el cambio sobre lo normal del paciente, más pequeño.

Motivo para cambiar: que cambie qué crisis se debilitan, cuánto o cuánto pesan las copias.

En sencillo: en log-amplitud, una crisis es "lo normal del paciente + un cambio". Si el cambio se multiplica por
0,5-0,7, la crisis sigue siendo la misma, pero floja (como bajar el volumen de una canción sin cambiar la canción):

    débil = fondo + factor × (clip − fondo)          (segundo a segundo, canal a canal, frecuencia a frecuencia)

Antes solo lo hacía la rama de ausencias (F04.20.TUSZ, con el fondo de toda la sesión). Ahora es para el detector
general y con el fondo CAUSAL de F02.05.TUSZ (el mismo que ve la red como segunda entrada).

Reglas (fijadas antes, plan de 2026-12-10):
    - Solo 🟩 absz, 🟥 fnsz y 🟦 gnsz. Nunca 🟪 tcsz: una tónico-clónica floja no existe.
    - Solo al ENTRENAR. Al examinar, nunca: el examen es la vida real.
    - El clip original y su copia se reparten su peso (mitad y mitad): la crisis no cuenta más por tener copia, y en
      cada paciente ⚡ y 💤 siguen pesando lo mismo (F02.06).
    - El factor de cada copia se sortea una vez, con semilla: siempre salen las mismas copias.
No se guarda nada en disco: la copia se fabrica al servir cada lote (red/clips/en_memoria.py).
"""

import numpy as np
import pandas as pd

from tfm_comun.fondo_paciente.parametros import TIPOS_DEBILITAR, FACTOR_DEBIL


def con_copias_debilitadas(filas, clase_positiva='ictal', tipos=TIPOS_DEBILITAR, factor=FACTOR_DEBIL, semilla=42):
    """Las filas de entrenamiento + una copia debilitada de cada crisis de los tipos elegidos.

    Parámetros:
        filas: de reparto_final.filas_entrenar() (con 'clase', 'tipo' y 'peso'), en el orden de sus clips (lfft).
    Devuelve:
        DataFrame con las filas originales (en su orden) y, detrás, las copias. Columnas nuevas:
            'origen': qué clip (posición en lfft) usa cada fila.  'factor_debil': 1 en las originales.
            'copia_debil': True en las copias. El peso de cada crisis copiada se reparte mitad y mitad.
    """
    f = filas.reset_index(drop=True).assign(origen=lambda d: np.arange(len(d)), factor_debil=1.0, copia_debil=False)
    elegidas = (f['clase'] == clase_positiva) & f['tipo'].isin(tipos)
    rng = np.random.default_rng(semilla)
    copias = f[elegidas].assign(factor_debil=rng.uniform(*factor, size=int(elegidas.sum())), copia_debil=True)
    f.loc[elegidas, 'peso'] = f.loc[elegidas, 'peso'] / 2
    copias['peso'] = copias['peso'] / 2
    return pd.concat([f, copias], ignore_index=True)


def debilitar(x, fondo, factor):
    """fondo + factor × (x − fondo). x: (clips, pasos, canales, frec); fondo: (clips, canales, frec); factor: (clips,).
    Sirve con numpy y con tensores de PyTorch."""
    return fondo[:, None] + factor[:, None, None, None] * (x - fondo[:, None])
