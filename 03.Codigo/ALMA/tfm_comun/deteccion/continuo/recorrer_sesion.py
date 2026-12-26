"""
Volver a poner nota a los clips cuyo "lo normal" cambia si no se olvida al paciente entre ficheros (F04.16.TUSZ).

Motivo para cambiar: que cambie qué clips se vuelven a puntuar o con qué redes.

Solo se rehace lo que cambia, para no repetir las 2 h de F04.06.TUSZ:
    - Ficheros que NO son el primero de su sesión (en el primero no hay nada que recordar).
    - Sus clips de los primeros 10 min y pico: después, la ventana de 10 min ya cae entera dentro del fichero.
    - Solo la DCRNN con entrada doble: XGBoost E0 no mira lo normal, así que su nota no cambia.
Las redes son las de F04.05.TUSZ, sin reentrenar, y cada paciente se examina con las de su pliegue (no lo vieron).
"""

import json
import time

import numpy as np
import pandas as pd

from tfm_comun.deteccion.ausencias.senal import limpiar_edf
from tfm_comun.deteccion.continuo.parametros import CLIP_S
from tfm_comun.deteccion.continuo.recorrer import clips_de_segundos, cortes_salto, lfft_segundos_de, notas_clips, por_segundo
from tfm_comun.fondo_paciente import parametros as PF
from tfm_comun.fondo_paciente.clips import fondo_de_clips
from tfm_comun.fondo_paciente.sesion import fondo_con_cola, nueva_cola
from tfm_comun.senal.remuestreo import FS_OBJETIVO

HASTA_S = PF.DESCARTE_INICIO_S + 60 * PF.MINUTOS_FONDO + PF.PASO_FONDO_S     # 620 s: desde aquí, la cola ya no pinta nada


def notas_de_sesion(ficheros, pliegue, redes, fondo_global, dispositivo, recordar=True):
    """La nota nueva de los clips que cambian en UNA sesión.

    Parámetros:
        ficheros: los EDF de la sesión, en orden (t000, t001...). redes: recorrer.redes_continuo().
        recordar: False = empezar de cero en cada fichero, como F04.06.TUSZ (sirve para comprobar que sale lo mismo).
    Devuelve: (notas, errores). notas: file, clip_desde_s, cola_s (cuánto se recordaba), usa_global y nota.
    """
    cola, partes, errores = None, [], []
    for i, f in enumerate(ficheros.itertuples(index=False)):
        try:
            senal, _, _ = limpiar_edf(f.ruta_edf)
            lfft_s, energia, _ = por_segundo(senal)
            segundos = lfft_segundos_de(lfft_s, energia)
            if i > 0 or not recordar:
                cortes = cortes_salto(senal.shape[1] / FS_OBJETIVO)
                cortes = cortes[cortes.desde_s < HASTA_S].reset_index(drop=True)
                if len(cortes):
                    usar = cola if recordar else None
                    fondos, _ = fondo_con_cola(segundos[:HASTA_S + PF.PASO_FONDO_S], usar)
                    fondo, usa_global = fondo_de_clips(fondos, cortes.desde_s.to_numpy(), PF.PASO_FONDO_S, fondo_global)
                    lfft = clips_de_segundos(lfft_s, energia, cortes.desde_s.to_numpy(), cortes.segundos_validos.to_numpy(), CLIP_S)
                    clips = pd.DataFrame({'patient': f.patient, 'session': f.session, 'file': f.file, 'clase': 'interictal',
                                          'clip_desde_s': cortes.desde_s, 'segundos_validos': cortes.segundos_validos})
                    notas = notas_clips(clips, lfft, fondo, {'pliegues': f'pliegue_{pliegue}'}, {}, redes, {}, dispositivo)
                    assert len(notas) == 1, f'Se esperaba una sola red y hay {list(notas)}'
                    partes.append(clips[['file', 'clip_desde_s']].assign(cola_s=0 if usar is None else len(usar), usa_global=usa_global,
                                                                         nota=np.round(next(iter(notas.values())), 5)))
            cola = nueva_cola(cola, segundos)
        except Exception as error:                              # un EDF roto no para todo: se apunta y se sigue
            errores.append({'patient': f.patient, 'file': f.file, 'error': f'{type(error).__name__}: {error}'})
    return (pd.concat(partes, ignore_index=True) if partes else pd.DataFrame(columns=['file', 'clip_desde_s', 'cola_s', 'usa_global', 'nota'])), errores


def recorrer_sesiones(ficheros, pliegue_de, carpeta, huella, redes, fondo_global, dispositivo, progreso=None):
    """Todos los pacientes, guardando cada uno (si se corta, sigue por donde iba). ficheros: solo sesiones con >= 2.

    huella: lo que define el cálculo; si no coincide con la guardada, se rehace. Devuelve (notas, errores, minutos).
    """
    inicio = time.perf_counter()
    carpeta.mkdir(parents=True, exist_ok=True)
    huella, ruta_huella = json.loads(json.dumps(huella, default=str)), carpeta / 'huella.json'
    if not (ruta_huella.exists() and json.loads(ruta_huella.read_text(encoding='utf-8')) == huella):
        for viejo in carpeta.glob('*.csv'):
            viejo.unlink()
        ruta_huella.write_text(json.dumps(huella, indent=4, ensure_ascii=False), encoding='utf-8')
    errores, grupos, pacientes = [], list(ficheros.groupby('patient', sort=True)), []
    for paciente, del_paciente in (grupos if progreso is None else progreso(grupos, desc='pacientes', unit='paciente')):
        ruta = carpeta / f'{paciente}.csv'
        pacientes.append(ruta)
        if ruta.exists():
            continue
        partes, fallos = [], []
        for _, sesion in del_paciente.sort_values('file').groupby('session', sort=True):
            notas, fallo = notas_de_sesion(sesion, int(pliegue_de[paciente]), redes, fondo_global, dispositivo)
            partes.append(notas)
            fallos += fallo
        errores += fallos
        if not fallos:                                          # con algún fallo no se da por hecho: se reintenta otra vez
            pd.concat(partes, ignore_index=True).to_csv(ruta, index=False)
    leidas = [pd.read_csv(r) for r in pacientes if r.exists()]
    return (pd.concat(leidas, ignore_index=True), pd.DataFrame(errores, columns=['patient', 'file', 'error']),
            (time.perf_counter() - inicio) / 60)
