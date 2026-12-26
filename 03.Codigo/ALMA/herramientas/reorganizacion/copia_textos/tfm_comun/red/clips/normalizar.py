"""Las cuatro formas de normalizar de F02.05 (adaptador/normalizacion.py), pero en PyTorch y lote a lote.

Motivo para cambiar: que se añada o cambie una forma de normalizar en los lotes.

Hace exactamente lo mismo que adaptador/normalizacion.normalizar() (F03.01 lo comprueba), pero sobre tensores, para
hacerlo al servir cada lote (en la GPU si la hay) en vez de guardar una copia normalizada de cada forma:
    'ninguna'    -> tal cual (log10 de µV).
    'clip'       -> a todo el clip se le resta su nivel medio.
    'clip_canal' -> a cada canal se le resta su nivel medio en el clip.
    'paciente'   -> a cada canal y frecuencia se le resta la media de su paciente (medias_por_paciente()).
    'global'     -> (solo aquí, para las redes) a cada canal y frecuencia se le resta la media y se divide por la
                    desviación de los clips de ENTRENAMIENTO (estadisticos_globales()), como Tang et al. (2022).
                    No quita el volumen: todos los clips se cambian con los mismos números, así que un clip que
                    llegaba más fuerte sigue más fuerte. Solo pone cada canal y frecuencia en una escala parecida
                    (las redes aprenden mal si unas entradas van de 0 a 1 y otras de 2 a 4; XGBoost no lo nota).
Al final, los huecos (NaN: relleno y canales sin señal) pasan a 0 = "lo normal".
"""

import numpy as np
import torch

from tfm_comun.adaptador.normalizacion import NORMALIZACIONES as NORMALIZACIONES_ADAPTADOR

NORMALIZACIONES = (*NORMALIZACIONES_ADAPTADOR, 'global')


def normalizar_lote(x, modo, medias=None, globales=None):
    """x: tensor float32 (lote, pasos, canales, frecuencias) con NaN. medias: (lote, canales, frecuencias) para 'paciente'.
    globales: (media, desviacion), tensores (canales, frecuencias), para 'global'."""
    assert modo in NORMALIZACIONES, f'modo {modo!r} desconocido: usa uno de {NORMALIZACIONES}'
    if modo == 'clip':
        x = x - torch.nanmean(x, dim=(1, 2, 3), keepdim=True)
    elif modo == 'clip_canal':
        x = x - torch.nanmean(x, dim=(1, 3), keepdim=True)
    elif modo == 'paciente':
        assert medias is not None, "Para 'paciente' hacen falta las medias de cada paciente (medias_por_paciente)."
        x = x - medias.unsqueeze(1)
    elif modo == 'global':
        assert globales is not None, "Para 'global' hacen falta (media, desviacion) de estadisticos_globales()."
        x = (x - globales[0]) / globales[1]
    return torch.nan_to_num(x, nan=0.0)


def medias_por_paciente(lfft, pacientes):
    """Media de cada paciente en cada canal y frecuencia, sin contar los huecos: (códigos, medias).

    Parámetros:
        lfft: clips (n, pasos, canales, frecuencias). pacientes: un código de paciente por clip.
    Devuelve:
        (nombres, medias): nombres de los pacientes y array float32 (pacientes, canales, frecuencias).
    Usar SOLO clips permitidos: en 🏥 TUSZ, los del paciente sin mirar la clase; en 🧒 CHB-MIT, los del estudio de la ronda.
    """
    pacientes = np.asarray(pacientes)
    nombres = np.unique(pacientes)
    medias = np.empty((len(nombres), lfft.shape[2], lfft.shape[3]), dtype=np.float32)
    for k, p in enumerate(nombres):
        with np.errstate(all='ignore'):
            medias[k] = np.nanmean(np.asarray(lfft[pacientes == p], dtype=np.float32), axis=(0, 1))
    return nombres, np.nan_to_num(medias, nan=0.0)


def estadisticos_globales(lfft, por_parte=4000):
    """Media y desviación de cada canal y frecuencia en unos clips, sin contar los huecos: (media, desviacion), float32
    (canales, frecuencias). Usar SOLO los clips de entrenamiento (nunca los del examen)."""
    suma = suma2 = cuenta = 0.0
    for inicio in range(0, len(lfft), por_parte):
        x = np.asarray(lfft[inicio:inicio + por_parte], dtype=np.float64)
        valido = ~np.isnan(x)
        x = np.where(valido, x, 0.0)
        suma = suma + x.sum(axis=(0, 1))
        suma2 = suma2 + (x ** 2).sum(axis=(0, 1))
        cuenta = cuenta + valido.sum(axis=(0, 1))
    cuenta = np.maximum(cuenta, 1)
    media = suma / cuenta
    desviacion = np.sqrt(np.maximum(suma2 / cuenta - media ** 2, 0.0))
    return media.astype(np.float32), np.maximum(desviacion, 1e-3).astype(np.float32)
