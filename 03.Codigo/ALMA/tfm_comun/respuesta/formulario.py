"""
El formulario que rellenan los tres modelos: siempre los mismos campos, sea cual sea el modelo.

Motivo para cambiar: que cambien los campos del JSON.

    {
      'modelo': 'deteccion', 'version': 'F04.25.TUSZ',
      'estado': 'con_hallazgos',                            con_hallazgos, sin_hallazgos, no_contesta o apagada
      'frase': '1 crisis detectada',                        para enseñarla tal cual
      'regla': 'Como mucho suenan a la vez 4 de 5...',      por qué contesta eso, en conjunto
      'hallazgos': [{                                       una ficha por aviso, por crisis detectada o por crisis clasificada
          'respuesta': 'crisis', 'frase': 'Crisis detectada',
          'desde_s': 120.0, 'hasta_s': 164.0,               a qué trozo del EEG se refiere
          'nota': {'valor': 4, 'liston': 3, 'que_mide': 'votos de 5 detectores'},
          'explicacion': {'regla': 'Suenan 4 de 5...', 'en_que_se_fijo': None},
          'comentarios': [], 'detalle': {...}}],            detalle: lo propio de cada modelo
      'comentarios': [...]
    }

La nota de un modelo NO se compara con la de otro: cada una mide una cosa (que_mide). Tampoco es la probabilidad de acertar.
en_que_se_fijo está vacío hasta la Fase 6 (explicabilidad).
"""

import math

CON_HALLAZGOS, SIN_HALLAZGOS, NO_CONTESTA, APAGADA = 'con_hallazgos', 'sin_hallazgos', 'no_contesta', 'apagada'


def numero(x):
    """Un número que se puede guardar en un JSON: float normal, o None si está vacío (NaN)."""
    if x is None or math.isnan(float(x)):
        return None
    return float(x)


def con_coma(x, decimales=2):
    """0.8 -> '0,80'. Corta en vez de redondear: así 0,699 no se lee como 0,70 cuando no ha llegado al listón."""
    return f'{math.floor(x * 10 ** decimales + 1e-9) / 10 ** decimales:.{decimales}f}'.replace('.', ',')


def nota(valor, liston, que_mide):
    """valor: None si esa respuesta no se ha decidido con una nota."""
    return {'valor': valor, 'liston': liston, 'que_mide': que_mide}


def hallazgo(respuesta, frase, desde_s, hasta_s, nota, regla, detalle, comentarios=()):
    """Una ficha: una cosa que ha encontrado el modelo."""
    return {'respuesta': respuesta, 'frase': frase, 'desde_s': numero(desde_s), 'hasta_s': numero(hasta_s), 'nota': nota,
            'explicacion': {'regla': regla, 'en_que_se_fijo': None}, 'comentarios': list(comentarios), 'detalle': detalle}


def contestar(modelo, version, frase, regla, hallazgos, comentarios=()):
    """El formulario entero de un modelo que sí contesta."""
    return {'modelo': modelo, 'version': version, 'estado': CON_HALLAZGOS if hallazgos else SIN_HALLAZGOS, 'frase': frase, 'regla': regla,
            'hallazgos': list(hallazgos), 'comentarios': list(comentarios)}


def sin_respuesta(modelo, estado, frase):
    """El formulario cuando no se ha podido (no_contesta) o no se ha querido (apagada) preguntar al modelo."""
    return {'modelo': modelo, 'version': None, 'estado': estado, 'frase': frase, 'regla': '', 'hallazgos': [], 'comentarios': []}
