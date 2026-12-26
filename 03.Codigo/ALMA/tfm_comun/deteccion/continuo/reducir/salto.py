"""
Reducir las falsas alarmas con clips cada 2 s y umbral relativo (F04.08.TUSZ, desde el 2026-12-15).

Motivo para cambiar: que cambie cómo se encadenan los cambios sobre la nota o cómo se prueba una cadena.

    nota bruta del modelo ──► suavizado ──► artefactos ──► umbral por sesión ──► RANGO en el examen ──► regla
                                                                                  (umbral relativo)      (con o sin
                                                                                                          retroalimentación)

El rango se calcula al final, con la nota ya cambiada: así la regla sigue siendo relativa ("la nota en el 1 % más alto")
y se traslada igual a los pliegues y a 🟢 eval. Nada usa etiquetas salvo la retroalimentación, que solo mira si una
alarma YA TERMINADA era falsa (lo que sabría el cuidador).
"""

import numpy as np
import pandas as pd

from tfm_comun.deteccion.continuo.alarmas import alarmas, medir, rango_propio
from tfm_comun.deteccion.continuo.parametros import CLIP_S, SALTO_S
from tfm_comun.deteccion.continuo.reducir.notas import sin_artefactos, suavizar, umbral_por_sesion
from tfm_comun.deteccion.continuo.reducir.parametros import CUANTIL_CALIBRACION, PICO_PLANO_UV, TOPE_RELATIVO
from tfm_comun.deteccion.continuo.reducir.retroalimentacion import alarmas_con_retroalimentacion


def nota_relativa(clips, nota, cambios, salto_s=SALTO_S):
    """La nota con los cambios que la tocan (suavizado, artefactos, umbral por sesión), pasada a su rango (0-1) entre
    todos los clips del examen. cambios: {'suavizado': {'segundos'}, 'artefactos': {'pico_max_uv'},
    'umbral_sesion': {'minutos'}, 'retroalimentacion': {...}} (los que no están, no se aplican).
    """
    nota = np.asarray(nota, dtype=float)
    if 'suavizado' in cambios:
        nota = suavizar(clips, nota, 1 + int(round(cambios['suavizado']['segundos'] / salto_s)))
    if 'artefactos' in cambios:
        nota = sin_artefactos(clips, nota, cambios['artefactos']['pico_max_uv'], PICO_PLANO_UV)
    if 'umbral_sesion' in cambios:
        nota, _ = umbral_por_sesion(clips, nota, cambios['umbral_sesion']['minutos'], None, CUANTIL_CALIBRACION)
    return rango_propio(nota)


def generador(clips, nota_rel, crisis, cambios, clip_s=CLIP_S, salto_s=SALTO_S):
    """Función (umbral, seguidos, fusion_s) -> alarmas, con la retroalimentación si está en `cambios`."""
    if 'retroalimentacion' in cambios:
        paso = cambios['retroalimentacion']['paso']
        return lambda u, s, f: alarmas_con_retroalimentacion(clips, nota_rel, crisis, u, s, f, paso, TOPE_RELATIVO,
                                                             clip_s, salto_s, relativo=True)[0]
    return lambda u, s, f: alarmas(clips, nota_rel, u, s, f, clip_s, salto_s)


def rejilla(generar, crisis, horas, umbrales, seguidos, fusiones):
    """Las cifras de todas las reglas (como alarmas.rejilla, con la sensibilidad de cada grupo)."""
    filas = []
    for u in umbrales:
        for s in seguidos:
            for f in fusiones:
                cifras, _, _ = medir(generar(u, s, f), crisis, horas)
                filas.append({'umbral': u, 'seguidos': s, 'fusion_s': f, **cifras})
    return pd.DataFrame(filas)
