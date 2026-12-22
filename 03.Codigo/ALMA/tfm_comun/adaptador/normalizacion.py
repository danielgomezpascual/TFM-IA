"""Normalizar los clips AL CARGARLOS (Fase 3): varias formas, para compararlas con datos y elegir la mejor.

Motivo para cambiar: que se añada o cambie una forma de normalizar.

Imagen: fase_02_preparacion/img/normalizar_por_clip.png

En los .npy de F02.05 va la log-FFT SIN normalizar (log10 de µV), con NaN en el relleno y en los canales sin señal.
Como está en logaritmo, restar un número es como dividir la señal: bajar o subir el volumen.

    'ninguna'      -> tal cual. La red ve el volumen real (una crisis suele llegar más fuerte).
    'clip'         -> a TODO el clip se le resta un solo nivel (la media de sus 16 canales). Quita el volumen
                      general (equipo, paciente), pero conserva qué canales llegan más fuertes que otros
                      (en una crisis focal, un lado de la cabeza "se enciende" más).
    'clip_canal'   -> a CADA canal se le resta su propio nivel en el clip. La red solo ve la forma del espectro
                      de cada canal. Es la más "limpia", pero quita también las dos cosas de arriba.
    'paciente'     -> a cada canal y frecuencia se le resta la media de ESE paciente (media_paciente()). Es lo
                      que mejor funcionó en el TUSZ antiguo; en la demo necesita una grabación previa del paciente.

En todas, al final los huecos (NaN) pasan a 0: "lo normal".
"""

import numpy as np

NORMALIZACIONES = ('ninguna', 'clip', 'clip_canal', 'paciente')


def normalizar(lfft, modo='clip', media=None):
    """Normaliza clips (clips, pasos, canales, frecuencias) de la forma `modo`. Devuelve float32 sin NaN.

    Parámetros:
        lfft: clips leídos de disco (con NaN en el relleno y en los canales sin señal).
        modo: uno de NORMALIZACIONES. media: solo para 'paciente', la de media_paciente() (canales, frecuencias).
    """
    assert modo in NORMALIZACIONES, f'modo {modo!r} desconocido: usa uno de {NORMALIZACIONES}'
    x = np.asarray(lfft, dtype=np.float32)
    with np.errstate(all='ignore'):
        if modo == 'clip':
            x = x - np.nanmean(x, axis=(1, 2, 3), keepdims=True)
        elif modo == 'clip_canal':
            x = x - np.nanmean(x, axis=(1, 3), keepdims=True)
        elif modo == 'paciente':
            assert media is not None, "Para 'paciente' hace falta media=media_paciente(...)"
            x = x - np.asarray(media, dtype=np.float32)[None, None]
    return np.nan_to_num(x, nan=0.0)


def media_paciente(lfft):
    """Media de un paciente en cada canal y frecuencia (canales, frecuencias), sin contar los huecos.

    Usar SOLO clips que se puedan usar sin hacer trampa: en 🏥 TUSZ, todos los del paciente sin mirar su clase
    (no usa etiquetas); en 🧒 CHB-MIT, solo los del estudio de cada ronda.
    """
    with np.errstate(all='ignore'):
        return np.nanmean(np.asarray(lfft, dtype=np.float32), axis=(0, 1))
