"""
El "candado" del examen final: los papeles de cada detector se escriben ANTES de abrir 🟢 eval y no pueden cambiar
después.

Motivo para cambiar: que cambie cómo se guardan o se comprueban los papeles del examen final.

En sencillo, como un sobre cerrado ante notario:
    1. Con EXAMEN_FINAL = False, el notebook escribe los papeles (qué detector da la nota oficial, cuál la extra, con qué
       reglas y de qué notebooks salen) y PARA antes de mirar nada de 🟢 eval.
    2. Con EXAMEN_FINAL = True, apunta la fecha de apertura y sigue.
    3. Si se vuelve a ejecutar con los MISMOS papeles, no pasa nada: sale lo mismo (los modelos no cambian).
    4. Si los papeles han CAMBIADO después de abrir (otra regla, otro modelo, un notebook de antes repetido), para: eso ya
       no sería el examen final, sino un examen más de prueba, y habría que contarlo así en la memoria.
"""

import hashlib
import json
import time
from pathlib import Path


class ExamenCerrado(Exception):
    """Se lanza a propósito con EXAMEN_FINAL = False: el notebook se para antes de mirar 🟢 eval."""


class PapelesCambiados(Exception):
    """Los papeles son distintos de los que había cuando se abrió 🟢 eval."""


def huella_papeles(papeles):
    """Un código corto que cambia si cambia cualquier cosa de los papeles."""
    texto = json.dumps(papeles, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(texto.encode('utf-8')).hexdigest()[:12]


def fijar_papeles(ruta, papeles, abrir):
    """Guarda los papeles (o comprueba que son los mismos si 🟢 eval ya se abrió). Devuelve el registro guardado.

    Parámetros:
        ruta: papeles_examen_final_tusz.json. papeles: diccionario con todo lo que define el examen.
        abrir: True = EXAMEN_FINAL (se apunta la fecha de apertura).
    Registro: {'papeles', 'huella', 'fijado' (fecha), 'abierto' (fecha o None), 'ejecuciones' (cuántas veces se abrió)}.
    """
    ruta = Path(ruta)
    huella = huella_papeles(papeles)
    ahora = time.strftime('%Y-%m-%d %H:%M')
    anterior = json.loads(ruta.read_text(encoding='utf-8')) if ruta.exists() else None
    if anterior and anterior.get('abierto'):
        if anterior['huella'] != huella:
            raise PapelesCambiados(
                f'🟢 eval se abrió el {anterior["abierto"]} con otros papeles (huella {anterior["huella"]}, ahora {huella}). '
                'Si cambias algo después de abrir eval, ya no es el examen final. Si de verdad quieres seguir, renombra '
                f'{ruta.name} y apúntalo en la memoria como "examen repetido después de mirar 🟢 eval".')
        registro = {**anterior, 'ejecuciones': anterior.get('ejecuciones', 1) + (1 if abrir else 0)}
    else:
        registro = {'papeles': papeles, 'huella': huella, 'fijado': ahora, 'abierto': ahora if abrir else None,
                    'ejecuciones': 1 if abrir else 0}
    ruta.write_text(json.dumps(registro, indent=4, ensure_ascii=False, default=str), encoding='utf-8')
    return registro


def parar_si_cerrado(examen_final, registro):
    """Con EXAMEN_FINAL = False, para el notebook aquí (antes de mirar 🟢 eval) con un mensaje que lo explica."""
    if not examen_final:
        raise ExamenCerrado(
            f'🔒 Examen final cerrado (EXAMEN_FINAL = False). Papeles fijados el {registro["fijado"]} (huella '
            f'{registro["huella"]}). Revísalos en la tabla de arriba; cuando estés seguro, pon EXAMEN_FINAL = True en §3 '
            'y vuelve a ejecutar el notebook entero. A partir de ahí, no cambies nada mirando el resultado.')
