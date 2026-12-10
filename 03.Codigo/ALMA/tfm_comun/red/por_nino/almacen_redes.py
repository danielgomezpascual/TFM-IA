"""
Guardar y volver a cargar las redes generales de 🧒 CHB-MIT (F03.04.CHB), para no entrenarlas dos veces.

Motivo para cambiar: que cambie dónde o cómo se guardan las redes.

Por qué se guardan: entrenar 19 redes × 3 semillas lleva su rato. Se guardan en disco y, si nada ha cambiado (misma
huella: mismos datos de F02.06, misma red, mismo entrenamiento, mismos niños), se reutilizan. F03.05.CHB (el ajuste
a cada niño) las cargará de aquí para afinarlas.

En disco (carpeta redes/ del notebook): una red por grupo y semilla, red_<grupo>_s<semilla>.pt, con:
    estado (los pesos), arquitectura, grupo, semilla, niños con los que aprendió, huella e historial de épocas.
"""

import hashlib
import json

import pandas as pd
import torch

from tfm_comun.red.modelo import crear_red


def huella(configuracion):
    """Un código corto que cambia si cambia cualquier cosa de la configuración (dict)."""
    texto = json.dumps(configuracion, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha1(texto.encode('utf-8')).hexdigest()[:12]


def ruta_red(carpeta, grupo, semilla):
    """redes/red_<grupo>_s<semilla>.pt"""
    return carpeta / f'red_{grupo}_s{semilla}.pt'


def guardar_red(carpeta, red, grupo, semilla, ninos_aprende, codigo, arquitectura, historial):
    """Guarda una red entrenada con todo lo necesario para saber de dónde sale."""
    carpeta.mkdir(parents=True, exist_ok=True)
    ruta = ruta_red(carpeta, grupo, semilla)
    torch.save({'estado': {k: v.detach().cpu() for k, v in red.state_dict().items()}, 'arquitectura': arquitectura,
                'grupo': grupo, 'semilla': int(semilla), 'ninos_aprende': list(ninos_aprende), 'huella': codigo,
                'historial': historial.to_dict('list')}, ruta)
    return ruta


def leer_guardada(carpeta, grupo, semilla, codigo):
    """El contenido guardado de una red si existe y tiene la misma huella; si no, None (hay que entrenarla)."""
    ruta = ruta_red(carpeta, grupo, semilla)
    if not ruta.exists():
        return None
    guardado = torch.load(ruta, map_location='cpu', weights_only=False)
    return guardado if guardado.get('huella') == codigo else None


def red_desde_guardada(guardado, dispositivo, n_canales=16, n_frecuencias=40):
    """Una red lista para poner notas a partir de lo guardado, y su historial."""
    red = crear_red(n_canales, n_frecuencias, guardado['arquitectura']).to(dispositivo)
    red.load_state_dict(guardado['estado'])
    red.eval()
    return red, pd.DataFrame(guardado['historial'])
