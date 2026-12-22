"""Que el relleno no delate la clase: cada 💤 de entrenamiento dura lo que un ⚡ del mismo paciente.

Motivo para cambiar: que cambie cómo se igualan las duraciones al entrenar.

Imagen: fase_02_preparacion/tusz/img/igualar_relleno.png

En sencillo: muchas crisis duran menos que un clip (12 s en 🏥 TUSZ). Esos clips se completan con "nada" (NaN,
el relleno). El 💤 casi nunca se queda corto. Resultado: "clip incompleto" = casi siempre crisis. La red lo
aprendería como atajo.

El arreglo: a cada clip 💤 de entrenamiento se le da la duración de un clip ⚡ del MISMO paciente, elegido al
azar (con semilla). Si el ⚡ elegido tenía 5 s de señal, de ese 💤 se usan solo sus 5 primeros segundos y el resto
pasa a relleno. Así, en cada paciente, la duración de los clips es igual en las dos clases y deja de ser pista.
Es como un examen en el que las preguntas fáciles y difíciles tienen la misma longitud: el largo ya no da pistas.

No se toca el .npy: se apunta en la columna 'segundos_entreno'. La Fase 3 lo aplica al cargar con recortar().
Al EXAMINAR no se recorta nada (se usa 'segundos_validos'): el examen es la vida real.
"""

import numpy as np
import pandas as pd

from tfm_comun.adaptador.log_fft import pasos_reales


def igualar_relleno(reparto, clase_positiva, semilla=42, grupos=('split', 'patient')):
    """Columna 'segundos_entreno': segundos de señal real de cada clip AL ENTRENAR.

    Parámetros:
        reparto: con 'entrenar', 'peso_entreno', 'patient', 'clase' y 'segundos_validos'.
        clase_positiva: 'ictal' o 'preictal'.
        semilla: para que el sorteo salga siempre igual.
        grupos: dentro de qué se sortea (🏥 TUSZ: cada paciente de cada partición; 🧒 CHB-MIT: cada ronda de cada niño).
    Devuelve:
        Copia del reparto con 'segundos_entreno' (= 'segundos_validos' salvo en el 💤 que entrena).
    """
    reparto = reparto.copy()
    reparto['segundos_entreno'] = reparto['segundos_validos'].astype(float)
    rng = np.random.default_rng(semilla)
    entreno = reparto[reparto.entrenar & (reparto.peso_entreno > 0)]
    for _, p in entreno.groupby(list(grupos), sort=True):
        duraciones = p.loc[p.clase == clase_positiva, 'segundos_validos'].to_numpy(dtype=float)
        calma = p[p.clase == 'interictal']
        if len(duraciones) == 0 or calma.empty:
            continue
        sorteo = rng.choice(duraciones, size=len(calma), replace=True)
        reparto.loc[calma.index, 'segundos_entreno'] = np.minimum(calma.segundos_validos.to_numpy(dtype=float), sorteo)
    return reparto


def recortar(lfft, segundos, paso_s=1):
    """Para la Fase 3, al cargar los clips: deja como relleno (NaN) lo que pasa de 'segundos' en cada clip.

    Parámetros:
        lfft: clips (clips, pasos, canales, frecuencias) leídos de disco.
        segundos: un número por clip ('segundos_entreno' al entrenar, 'segundos_validos' al examinar).
    Devuelve:
        Copia float32 con NaN en los pasos de relleno (los últimos del clip).
    """
    x = np.array(lfft, dtype=np.float32, copy=True)
    x[~mascara_pasos(segundos, x.shape[1], paso_s)] = np.nan
    return x


def mascara_pasos(segundos, pasos, paso_s=1):
    """Máscara (clips, pasos): True = paso con señal real, False = relleno. Para que la red ignore el relleno."""
    return np.arange(pasos)[None, :] < pasos_reales(segundos, paso_s)[:, None]


def tabla_relleno(entreno, columna, clase_positiva, pasos, columna_peso='peso_entreno'):
    """Por clase: clips, % con relleno y pasos reales de media, contando con los pesos.

    Parámetros:
        entreno: las filas que entrenan. columna: 'segundos_validos' (antes) o 'segundos_entreno' (después).
        pasos: pasos de un clip completo (12 en 🏥 TUSZ).
    """
    filas = {}
    for clase in [clase_positiva, 'interictal']:
        c = entreno[(entreno.clase == clase) & (entreno[columna_peso] > 0)]
        w, reales = c[columna_peso], pasos_reales(c[columna])
        filas[clase] = {'clips': len(c),
                        '% con relleno': 100 * float(np.average(reales < pasos, weights=w)),
                        'pasos reales (media)': float(np.average(reales, weights=w))}
    tabla = pd.DataFrame(filas).T
    tabla['clips'] = tabla['clips'].astype(int)
    return tabla
