"""
La pérdida del preentreno: cuánto se equivoca la red al adivinar el espectro del segundo siguiente (F03.06).

Motivo para cambiar: que cambie qué se adivina o cómo se mide el error.

En sencillo: con la memoria de cada canal tras el segundo t, la red adivina sus 40 frecuencias en el segundo t + 1.
El error es la media de (adivinado − real)² en los segundos que tienen señal en t y en t + 1 (el relleno no cuenta).

Referencia "copiar": adivinar que el segundo siguiente es IGUAL al actual. Es lo más tonto que se puede hacer y
acierta bastante (el EEG cambia poco de un segundo al siguiente). La red solo ha aprendido algo si lo mejora.
"""

import torch


def _validos(mascara):
    """(lote, pasos-1): True donde hay señal en t y en t + 1."""
    return mascara[:, :-1] & mascara[:, 1:]


def perdida_siguiente(prediccion, x, mascara):
    """prediccion: (lote, pasos, nodos, frecuencias) hecha tras cada segundo; x: el clip normalizado. Media del error²."""
    error = ((prediccion[:, :-1] - x[:, 1:]) ** 2).mean(dim=(-1, -2))       # (lote, pasos-1)
    validos = _validos(mascara).float()
    return (error * validos).sum() / validos.sum().clamp(min=1)


def perdida_copiar(x, mascara):
    """La referencia: el error² de adivinar que el segundo siguiente es igual al actual."""
    error = ((x[:, :-1] - x[:, 1:]) ** 2).mean(dim=(-1, -2))
    validos = _validos(mascara).float()
    return (error * validos).sum() / validos.sum().clamp(min=1)
