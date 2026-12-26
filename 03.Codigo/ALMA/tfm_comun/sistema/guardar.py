"""
La carpeta de cada ejecución del sistema.

Motivo para cambiar: que cambie qué se guarda de una ejecución o con qué nombres.

    <fecha_hora>_<fichero>/
        configuracion.json           qué EDF, qué piezas encendidas, qué modelos y qué lectura
        resultados_por_ventana.csv   la nota de cada minuto (predicción) y de cada 2 s (detección)
        respuestas.json              el JSON de cada modelo, tal como lo devuelve
        eventos.csv                  avisos, crisis detectadas y crisis marcadas, con su tipo (lo mismo, en tabla)
        resumen.json                 lo que contesta cada pieza y todos los avisos
        figura.png                   la señal con todo encima
"""

import json
import time
from pathlib import Path

import matplotlib
import mne
import numpy as np
import torch
import xgboost

from tfm_comun.senal.remuestreo import FS_OBJETIVO
from tfm_comun.sistema.lectura import CANALES

FICHEROS = ['configuracion.json', 'respuestas.json', 'resultados_por_ventana.csv', 'eventos.csv', 'resumen.json', 'figura.png']


def hora(segundo):
    """Segundos desde el principio del fichero, como reloj: 3725 -> '1:02:05'."""
    s = int(segundo)
    return f'{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}'


def carpeta_nueva(raiz, fichero):
    """Una carpeta que no existía: <fecha_hora>_<fichero>, con _2, _3... si ya hay otra del mismo segundo."""
    base = Path(raiz) / f'{time.strftime("%Y-%m-%d_%H-%M-%S")}_{fichero}'
    carpeta, n = base, 1
    while carpeta.exists():
        n += 1
        carpeta = base.with_name(f'{base.name}_{n}')
    carpeta.mkdir(parents=True)
    return carpeta


def _json(ruta, datos):
    ruta.write_text(json.dumps(datos, indent=4, ensure_ascii=False, default=str), encoding='utf-8')


def configuracion(r, dispositivo):
    e = r.entrada
    return {'fecha': time.strftime('%Y-%m-%d %H:%M:%S'), 'edf': str(e.ruta), 'corpus': e.corpus, 'paciente': e.paciente, 'duracion_s': round(e.duracion_s, 3), 'fs_original_hz': e.fs,
            'fs_hz': FS_OBJETIVO, 'canales': CANALES, 'canales_que_faltan': e.faltan, 'canales_quitados_a_proposito': e.quitados, 'agujas_hz': e.agujas_hz, 'interruptores': r.interruptores, 'modelos': r.modelos,
            'dispositivo': str(dispositivo), 'versiones': {m.__name__: m.__version__ for m in (np, mne, torch, xgboost, matplotlib)}}


def resumen(r):
    return {'fichero': r.entrada.fichero, 'respuestas': r.frases, 'eventos': {k: int(v) for k, v in r.eventos.evento.value_counts().items()},
            'crisis_marcadas_por_el_neurologo': None if r.entrada.marcas is None else len(r.entrada.marcas),
            'avisos': r.avisos.to_dict('records'), 'tarda_s': round(r.segundos, 1), 'nota': 'este resumen no mide si acierta'}


def guardar(r, raiz, dispositivo):
    """Crea la carpeta de esta ejecución y devuelve su ruta."""
    from tfm_comun.sistema.figura import figura                                    # aquí: solo hace falta si se guarda
    carpeta = carpeta_nueva(raiz, r.entrada.fichero)
    _json(carpeta / 'configuracion.json', configuracion(r, dispositivo))
    _json(carpeta / 'respuestas.json', r.respuestas)
    _json(carpeta / 'resumen.json', resumen(r))
    r.ventanas.to_csv(carpeta / 'resultados_por_ventana.csv', index=False)
    ev = r.eventos
    ev.assign(hora=[hora(s) for s in ev.aviso_s.fillna(ev.inicio_s)]).to_csv(carpeta / 'eventos.csv', index=False)
    if r.senal is not None:
        fig = figura(r)
        fig.savefig(carpeta / 'figura.png', dpi=130, bbox_inches='tight')
        fig.clear()
        matplotlib.pyplot.close(fig)
    return carpeta
