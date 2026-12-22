"""
Alarmas con retroalimentación (F04.08.TUSZ): el umbral de cada paciente sube un poco cada vez que una de sus alarmas
resulta FALSA, como si el cuidador la marcara en la app ("esto no era una crisis").

Motivo para cambiar: que cambie cómo aprende el umbral de las falsas alarmas (cuánto sube, cuándo, hasta dónde).

En sencillo: es lo que haría una persona con un detector de humo que salta al cocinar: le baja un poco la sensibilidad.
Se simula de forma honesta, en el orden en que ocurren los avisos: una alarma solo cuenta como marcada cuando ya ha
terminado (y ya no se puede juntar con la siguiente). Las crisis se usan solo para saber si una alarma ya terminada
era falsa, que es lo que sabría el cuidador.

Con paso = 0 da EXACTAMENTE las mismas alarmas que alarmas.alarmas() (se comprueba en el notebook).
"""

import numpy as np
import pandas as pd

from tfm_comun.deteccion.continuo.parametros import CLIP_S
from tfm_comun.deteccion.continuo.reducir.parametros import TOPE_UMBRAL


def _crisis_por_fichero(crisis):
    return {f: list(zip(g.inicio_s.astype(float), g.fin_s.astype(float))) for f, g in crisis.groupby('file')}


def alarmas_con_retroalimentacion(clips, nota, crisis, umbral, seguidos, fusion_s, paso, tope=TOPE_UMBRAL,
                                  clip_s=CLIP_S, salto_s=None, relativo=False):
    """Las alarmas de una regla cuyo umbral sube `paso` (hasta `tope`) con cada falsa alarma del mismo paciente.

    Con relativo=True (umbral relativo de F04.07.TUSZ, desde el 2026-12-15) el umbral es un rango (0,99 = la nota en
    el 1 % más alto) y cada falsa alarma estrecha esa parte de arriba un `paso` (0,2 = un 20 %): 1 % -> 0,8 % -> 0,64 %...
    salto_s: cada cuántos segundos empieza un clip (None = clip_s, clips seguidos sin solape, como antes).

    Parámetros:
        clips: alarmas.ordenar(clips) (patient, file, clip_desde_s). nota: array en el mismo orden.
        crisis: las crisis (file, inicio_s, fin_s): solo para saber si una alarma TERMINADA era falsa.
    Devuelve: (alarmas, umbral_final): DataFrame (file, inicio_s, fin_s, aviso_s) como alarmas.alarmas(), y una Serie
    con el umbral con el que acabó cada paciente.
    """
    paciente = clips.patient.astype(str).to_numpy()
    fichero = clips.file.astype(str).to_numpy()
    desde = clips.clip_desde_s.to_numpy(float).tolist()
    nota = np.asarray(nota, dtype=float).tolist()
    de_fichero = _crisis_por_fichero(crisis)
    filas, umbral_final = [], {}
    estado = {'abierta': None}                      # la alarma en curso: [file, inicio, fin, aviso]
    u = umbral

    def cerrar():
        nonlocal u
        a = estado['abierta']
        if a is None:
            return
        filas.append(tuple(a))
        if not any(i < a[2] and f > a[1] for i, f in de_fichero.get(a[0], ())):   # no toca ninguna crisis: falsa
            u = min(1 - (1 - u) * (1 - paso) if relativo else u + paso, tope)
        estado['abierta'] = None

    n = len(nota)
    cambio_fichero = np.ones(n, bool)
    cambio_fichero[1:] = fichero[1:] != fichero[:-1]
    cambio_paciente = np.ones(n, bool)
    cambio_paciente[1:] = paciente[1:] != paciente[:-1]
    hueco = np.zeros(n, bool)
    salto = clip_s if salto_s is None else salto_s
    hueco[1:] = np.abs(np.diff(np.asarray(desde)) - salto) > 1e-6
    cambio_fichero, cambio_paciente, hueco = cambio_fichero.tolist(), cambio_paciente.tolist(), hueco.tolist()
    racha = 0
    for i in range(n):
        if cambio_fichero[i]:
            cerrar()
            racha = 0
            if cambio_paciente[i]:
                if i > 0:
                    umbral_final[paciente[i - 1]] = u
                u = umbral                                              # cada paciente empieza con el umbral de la regla
        elif hueco[i]:
            racha = 0                                                   # hueco de tiempo: la racha se corta
        arriba = nota[i] >= u
        racha = racha + 1 if arriba else 0
        a = estado['abierta']
        if arriba and racha >= seguidos:
            if a is not None and (racha > seguidos or (fusion_s > 0 and desde[i] - a[2] < fusion_s)):
                a[2] = desde[i] + clip_s                                # sigue la misma alarma (o se junta)
            else:
                cerrar()
                estado['abierta'] = [fichero[i], desde[i], desde[i] + clip_s, desde[i] + clip_s]
        elif a is not None and (fusion_s <= 0 or desde[i] + salto - a[2] >= fusion_s):
            cerrar()                                                    # ya no se puede juntar con nada: terminada
    cerrar()
    if len(nota):
        umbral_final[paciente[-1]] = u
    al = pd.DataFrame(filas, columns=['file', 'inicio_s', 'fin_s', 'aviso_s'])
    return al.sort_values(['file', 'inicio_s']).reset_index(drop=True), pd.Series(umbral_final, name='umbral_final')
