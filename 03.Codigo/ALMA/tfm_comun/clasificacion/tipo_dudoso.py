"""Cuándo el clasificador debe decir "no lo sé, que lo mire el médico" (F05.39.TUSZ).

Motivo para cambiar: que cambie la seguridad que se le pide para dar un tipo.

No cambia ningún modelo: mira lo que ha contestado el clasificador de F05.33.
    1. Si dice ausencia, se queda: la decide el especialista por el ritmo.
    2. Si no, se compara focal con generalizada. Seguridad = lo que pesa la ganadora entre las dos (va del 50 al 100 %).
    3. Si la seguridad no llega al listón, el tipo es dudoso.

La aplica el propio clasificador (clasificador.py): quien lo use no tiene que llamar a esto.
    responder(tabla)    también vale con las notas guardadas de validación cruzada, para medirla (F05.39.TUSZ)
"""

import numpy as np

LISTON = 0.70                      # elegido el 2026-12-25 mirando 🔵 train y 🟡 dev: con más, se calla demasiado
DUDOSO = 'dudoso'
FRASE = {'CF': 'Focal', 'GN': 'Generalizada', 'AB': 'Ausencia', DUDOSO: 'No lo sé: que lo mire el médico'}


def _contestado(tabla):
    """El tipo que dijo el clasificador. En las notas guardadas es 'prediccion' ('tipo' es ahí la etiqueta de TUSZ: fnsz, gnsz...)."""
    return (tabla['prediccion'] if 'prediccion' in tabla else tabla['tipo']).to_numpy(object)


def seguridad(tabla):
    """De 0,5 (cara o cruz) a 1 (seguro). Vacía en las ausencias: no se deciden comparando focal con generalizada."""
    tipo = _contestado(tabla)
    gn = tabla.prob_GN.to_numpy(float) / (tabla.prob_GN + tabla.prob_CF).to_numpy(float)
    return np.where(tipo == 'AB', np.nan, np.maximum(gn, 1 - gn))


def responder(tabla, liston=LISTON):
    """La misma tabla con tres columnas más: respuesta ('CF', 'GN', 'AB' o 'dudoso'), seguridad_tipo y frase."""
    tipo = _contestado(tabla)
    s = seguridad(tabla)
    respuesta = np.where(np.isnan(s) | (s >= liston), tipo, DUDOSO)
    return tabla.assign(respuesta=respuesta, seguridad_tipo=s, frase=[FRASE.get(r, '') for r in respuesta])
