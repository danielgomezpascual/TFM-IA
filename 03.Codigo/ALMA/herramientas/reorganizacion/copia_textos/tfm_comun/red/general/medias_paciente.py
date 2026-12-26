"""
Las medias de cada paciente para la normalización 'paciente' de la red general de 🏥 TUSZ (F03.05.TUSZ).

Motivo para cambiar: que cambie de qué clips sale la media de cada paciente.

En sencillo: con la normalización 'paciente', a cada canal y frecuencia se le resta "lo normal" de ese paciente. Esa
media tiene que salir de los MISMOS clips al entrenar y al examinar:
    - Al examinar (red/general/puntuar.py), la media sale de todos los clips del paciente en el examen (el EEG real,
      casi todo 💤, sin mirar la clase).
    - Al entrenar, los clips están equilibrados (en cada paciente, ⚡ y 💤 pesan lo mismo, F02.06.TUSZ). Si la media
      saliera de ellos, llevaría media crisis dentro: la red aprendería con una escala y examinaría con otra.
Por eso aquí se calcula la media de cada paciente de 🔵 train y 🟡 dev con TODOS sus clips del examen natural
(filas_examinar), igual que al examinar. No mira la clase. Se calcula una vez y se guarda en disco (son unos
200.000 clips): si nada cambia (misma huella), se lee.
"""

import numpy as np

from tfm_comun.red.clips.carga import cargar_lfft
from tfm_comun.red.clips.normalizar import medias_por_paciente
from tfm_comun.red.clips.reparto_final import filas_examinar
from tfm_comun.red.general.parametros import PARTE_EXAMEN
from tfm_comun.red.por_nino.almacen_redes import huella


def _partes_por_paciente(filas, parte):
    """Listas de pacientes que suman unas `parte` filas, sin partir ningún paciente."""
    partes, corte, acumulado = [], [], 0
    for paciente, n in filas.groupby('patient', sort=False).size().items():
        corte.append(paciente)
        acumulado += n
        if acumulado >= parte:
            partes.append(corte)
            corte, acumulado = [], 0
    return partes + ([corte] if corte else [])


def medias_naturales(reparto, ruta_clips, ruta_guardado, base_huella, splits=('train', 'dev'), parte=PARTE_EXAMEN,
                     progreso=None):
    """(nombres, medias) de cada paciente con todos sus clips del examen natural. Lo mismo que pide ClipsEnMemoria.

    Parámetros:
        reparto: el de F02.06.TUSZ. ruta_guardado: fichero .npz donde se guarda (se reutiliza si la huella coincide).
        base_huella: lo que define los datos (fechas de F02.05/F02.06). splits: particiones (🟢 eval no hace falta).
    Devuelve: (nombres, medias): array de pacientes y float32 (pacientes, canales, frecuencias).
    """
    filas = filas_examinar(reparto, split=list(splits)).drop_duplicates('id_clip').reset_index(drop=True)
    codigo = huella({**base_huella, 'splits': list(splits), 'clips': len(filas),
                     'pacientes': sorted(filas.patient.unique())})
    # 1) ¿Ya está calculado con la misma huella?
    if ruta_guardado.exists():
        guardado = np.load(ruta_guardado, allow_pickle=False)
        if str(guardado['huella']) == codigo:
            return guardado['nombres'], guardado['medias']
    # 2) Por partes de pacientes enteros: leer sus clips y sacar la media de cada uno
    nombres, medias = [], []
    partes = _partes_por_paciente(filas, parte)
    for pacientes in (partes if progreso is None else progreso(partes, leave=False)):
        trozo = filas[filas.patient.isin(pacientes)]
        n, m = medias_por_paciente(cargar_lfft(trozo, ruta_clips), trozo.patient.to_numpy())
        nombres.append(n)
        medias.append(m)
    nombres, medias = np.concatenate(nombres).astype(str), np.concatenate(medias).astype(np.float32)
    # 3) Guardar
    ruta_guardado.parent.mkdir(parents=True, exist_ok=True)
    np.savez(ruta_guardado, nombres=nombres, medias=medias, huella=np.array(codigo))
    return nombres, medias


def completar_medias(medias, lfft, filas):
    """Añade la media de los pacientes de `filas` que no estén en `medias` (sacada de sus propios clips de `filas`).

    Por si algún paciente entrena sin tener clips en el examen natural (no debería pasar: se avisa con el número).
    Devuelve ((nombres, medias), cuántos se han añadido).
    """
    nombres, valores = medias
    faltan = sorted(set(filas.patient) - set(nombres))
    if not faltan:
        return (nombres, valores), 0
    posiciones = np.flatnonzero(filas.patient.isin(faltan).to_numpy())
    n, m = medias_por_paciente(lfft[posiciones], filas.patient.to_numpy()[posiciones])
    return (np.concatenate([nombres, n]), np.concatenate([valores, m]).astype(np.float32)), len(faltan)
