"""
Lectura del fichero de resumen de cada paciente de 🧒 CHB-MIT (chbXX/chbXX-summary.txt).

Motivo para cambiar: que cambie el formato del resumen o cómo se ordenan los ficheros en el tiempo.

Qué trae el resumen de cada paciente:
    - Los canales de los EDF (y cuándo cambian: "Channels changed:").
    - Por fichero: hora de inicio y de fin (de reloj) y cuántas crisis tiene.
    - Por crisis: segundo de inicio y de fin dentro del fichero.
Es la única fuente de las crisis (los .seizures dicen lo mismo, en binario).

La hora de reloj: los ficheros de un paciente van casi seguidos, así que con la hora de inicio de cada uno
se puede poner todo en una sola línea de tiempo (segundos desde el inicio del primer fichero). Las horas
pueden pasar de 24 ('24:30:33') o volver a empezar al cambiar de día ('23:59' -> '00:01'): las dos
cosas se tienen en cuenta. chb24 no trae horas: su línea de tiempo queda vacía (NaN).
"""

import re
from functools import lru_cache

import numpy as np
import pandas as pd

from tfm_comun.entorno.rutas import RUTA_CHBMIT

UN_DIA_S = 24 * 3600

_FICHERO = re.compile(r'^File Name:\s*(\S+)', re.IGNORECASE)
_INICIO = re.compile(r'^File Start Time:\s*(\d+):(\d+):(\d+)', re.IGNORECASE)
_FIN = re.compile(r'^File End Time:\s*(\d+):(\d+):(\d+)', re.IGNORECASE)
_N_CRISIS = re.compile(r'^Number of Seizures in File:\s*(\d+)', re.IGNORECASE)
_CRISIS = re.compile(r'^Seizure\s*(\d*)\s*(Start|End)\s*Time\s*:\s*(\d+)\s*seconds?', re.IGNORECASE)
_CANAL = re.compile(r'^Channel\s+(\d+):\s*(.*)$', re.IGNORECASE)
_CAMBIO_CANALES = re.compile(r'^Channels (in EDF Files|changed)', re.IGNORECASE)


def _segundos(h, m, s):
    return int(h) * 3600 + int(m) * 60 + int(s)


@lru_cache(maxsize=None)
def _leer(paciente):
    """Lee el resumen de un paciente una sola vez (se guarda en memoria) y devuelve (ficheros, crisis)."""
    ruta = RUTA_CHBMIT / paciente / f'{paciente}-summary.txt'
    assert ruta.exists(), f'No encuentro el resumen {ruta}.'

    ficheros, crisis = [], []
    canales, bloque, leyendo_canales = [], 0, False
    actual = None
    pendiente = {}   # {fichero: inicios de crisis leídos cuyo fin aún no ha salido}

    for linea in ruta.read_text(encoding='utf-8', errors='replace').splitlines():
        linea = linea.strip()
        if _CAMBIO_CANALES.match(linea):
            canales, leyendo_canales = [], True
            bloque += 1
            continue
        if (m := _CANAL.match(linea)) and leyendo_canales:
            canales.append(m.group(2).strip())
            continue
        if (m := _FICHERO.match(linea)):
            leyendo_canales = False
            actual = {'patient': paciente, 'file': m.group(1).replace('.edf', ''),
                      'reloj_inicio': None, 'reloj_fin': None, 'n_crisis_resumen': 0,
                      'bloque_canales': bloque, 'canales_resumen': ';'.join(canales)}
            ficheros.append(actual)
            continue
        if actual is None:
            continue
        if (m := _INICIO.match(linea)):
            actual['reloj_inicio'] = _segundos(*m.groups())
        elif (m := _FIN.match(linea)):
            actual['reloj_fin'] = _segundos(*m.groups())
        elif (m := _N_CRISIS.match(linea)):
            actual['n_crisis_resumen'] = int(m.group(1))
        elif (m := _CRISIS.match(linea)):
            # Se emparejan inicio y fin por ORDEN, no por el número: el resumen tiene erratas
            # (en chb09_08 la segunda crisis pone 'Seizure 1 End Time').
            que, segundo = m.group(2).lower(), int(m.group(3))
            if que == 'start':
                pendiente.setdefault(actual['file'], []).append(segundo)
            else:
                assert pendiente.get(actual['file']), f'{actual["file"]}: fin de crisis sin inicio en el resumen.'
                inicio = pendiente[actual['file']].pop(0)
                crisis.append({'patient': paciente, 'file': actual['file'], 'inicio_s': float(inicio),
                               'fin_s': float(segundo)})

    sueltas = {f: s for f, s in pendiente.items() if s}
    assert not sueltas, f'{paciente}: crisis sin hora de fin en el resumen: {sueltas}'
    ficheros = _linea_de_tiempo(pd.DataFrame(ficheros))
    crisis = pd.DataFrame(crisis, columns=['patient', 'file', 'inicio_s', 'fin_s'])
    crisis['duracion_s'] = crisis.fin_s - crisis.inicio_s
    crisis['n_en_fichero'] = crisis.groupby('file').cumcount() + 1
    return ficheros, crisis


def _linea_de_tiempo(ficheros):
    """Añade t_inicio_s y t_fin_s: segundos desde el inicio del primer fichero del paciente.

    Si una hora de inicio es anterior a la del fichero anterior, es que ha cambiado el día: se suman 24 h.
    Si la hora de fin es anterior a la de inicio, el fichero cruza la medianoche: también se suman 24 h.
    """
    if ficheros.reloj_inicio.isna().any():
        ficheros['t_inicio_s'] = np.nan
        ficheros['t_fin_s'] = np.nan
        return ficheros
    desfase, anterior, inicios, fines = 0, None, [], []
    for ini, fin in zip(ficheros.reloj_inicio, ficheros.reloj_fin):
        if anterior is not None and ini + desfase < anterior:
            desfase += UN_DIA_S
        t_ini = ini + desfase
        t_fin = fin + desfase + (UN_DIA_S if fin < ini else 0)
        inicios.append(t_ini)
        fines.append(t_fin)
        anterior = t_ini
    origen = inicios[0]
    ficheros['t_inicio_s'] = [t - origen for t in inicios]
    ficheros['t_fin_s'] = [t - origen for t in fines]
    return ficheros


def ficheros_paciente(paciente):
    """Una fila por fichero del resumen de un paciente.

    Columnas: patient, file, reloj_inicio / reloj_fin (segundos de reloj, tal como vienen),
    t_inicio_s / t_fin_s (segundos desde el inicio del primer fichero del paciente; NaN si no hay horas),
    n_crisis_resumen, bloque_canales (cambia cada vez que cambian los canales) y canales_resumen ('A;B;...').
    """
    return _leer(paciente)[0].copy()


def crisis_paciente(paciente):
    """Una fila por crisis de un paciente: patient, file, inicio_s, fin_s (dentro del fichero),
    duracion_s y n_en_fichero (1, 2... dentro de su fichero)."""
    return _leer(paciente)[1].copy()
