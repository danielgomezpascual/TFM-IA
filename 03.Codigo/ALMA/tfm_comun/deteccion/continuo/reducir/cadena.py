"""
Aplicar de golpe los cambios que se quedaron en F03.08.TUSZ (regla_reducida_tusz.json) a unas notas en continuo.

Motivo para cambiar: que cambie el orden en que se aplican los cambios o qué cambios hay.

Sirve para juzgar a otros modelos (p. ej. los reentrenados con casi crisis en F03.10.TUSZ) con EL MISMO posprocesado:
los mismos cambios y parámetros; solo se vuelve a buscar el umbral, los clips seguidos y la fusión, porque al cambiar
el modelo cambia la escala de sus notas.

Orden (el de la escalera de F03.08.TUSZ): suavizado → artefactos → umbral por sesión (cambian la nota) →
retroalimentación (cambia cómo salen las alarmas).

También sirve para la comparación de CADENAS COMPLETAS de F03.08.TUSZ (§6b, añadida después de mirar, 2026-12-03):
la escalera decide paso a paso y puede dejarse una combinación mejor (como subir una montaña mirando solo el escalón
siguiente). Por eso se prueban todas las combinaciones de los cambios (todas_las_cadenas) y se elige la mejor entera.
"""

from itertools import combinations

from tfm_comun.deteccion.continuo.alarmas import alarmas
from tfm_comun.deteccion.continuo.reducir.notas import sin_artefactos, suavizar, umbral_por_sesion
from tfm_comun.deteccion.continuo.reducir.retroalimentacion import alarmas_con_retroalimentacion


def nota_con_cambios(clips, nota, cambios):
    """La nota tras los cambios que tocan la nota. cambios: el diccionario 'cambios' de regla_reducida_tusz.json."""
    if 'suavizado' in cambios:
        nota = suavizar(clips, nota, cambios['suavizado']['ventana'])
    if 'artefactos' in cambios:
        c = cambios['artefactos']
        nota = sin_artefactos(clips, nota, c['pico_max_uv'], c['pico_min_uv'])
    if 'umbral_sesion' in cambios:
        c = cambios['umbral_sesion']
        nota, _ = umbral_por_sesion(clips, nota, c['minutos'], c.get('nivel_referencia'), c['cuantil'])
    return nota


def generador_con_cambios(clips, nota, crisis, cambios):
    """Función (umbral, seguidos, fusion_s) -> alarmas, con todos los cambios aplicados (también la retroalimentación)."""
    nota = nota_con_cambios(clips, nota, cambios)
    if 'retroalimentacion' in cambios:
        paso, tope = cambios['retroalimentacion']['paso'], cambios['retroalimentacion']['tope']
        return lambda u, s, f: alarmas_con_retroalimentacion(clips, nota, crisis, u, s, f, paso, tope)[0]
    return lambda u, s, f: alarmas(clips, nota, u, s, f)


def todas_las_cadenas(cambios_posibles):
    """Todas las combinaciones de los cambios (cada uno está o no está), en el orden de la escalera.

    Con 4 cambios salen 2^4 = 16 cadenas, desde () (la base, sin cambios) hasta las 4 juntas.
    """
    cambios_posibles = list(cambios_posibles)
    return [tuple(c) for n in range(len(cambios_posibles) + 1) for c in combinations(cambios_posibles, n)]


def nombre_cadena(cadena):
    """'suavizado + umbral_sesion' (o 'base' si no tiene ningún cambio)."""
    return ' + '.join(cadena) if cadena else 'base'


def fijar_referencias(clips, nota, cambios):
    """Una copia de `cambios` con el nivel de referencia del umbral por sesión calculado SOBRE LA NOTA DE ESA CADENA.

    El nivel de referencia (lo habitual de las sesiones de 🟡 dev, sin etiquetas) depende de la nota que le llega:
    con suavizado y sin artefactos no es el mismo que con los dos. Se calcula con los cambios que van ANTES (suavizado,
    artefactos) y se guarda, para aplicarlo tal cual en 🟢 eval.
    """
    cambios = {k: dict(v) for k, v in cambios.items()}
    if 'umbral_sesion' in cambios:
        previos = {k: v for k, v in cambios.items() if k in ('suavizado', 'artefactos')}
        c = cambios['umbral_sesion']
        _, info = umbral_por_sesion(clips, nota_con_cambios(clips, nota, previos), c['minutos'], None, c['cuantil'])
        c['nivel_referencia'] = float(info['nivel_referencia'])
    return cambios
