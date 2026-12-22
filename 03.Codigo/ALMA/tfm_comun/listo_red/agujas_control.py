"""¿Siguen delatando la clase las agujas después de la muesca? Se compara con frecuencias de control, sin pitido.

Motivo para cambiar: que cambie cómo se comprueba que la muesca de F02.05 ha quitado el pitido.

Imagen: fase_02_preparacion/chbmit/img/agujas_con_control.png

En sencillo. F02.05 midió el pitido así: cuánto sobresale la frecuencia de la aguja (p. ej. 32 Hz) de sus vecinas
(±2 y ±3 Hz). Antes de la muesca, eso es el pitido. DESPUÉS de la muesca, a 32 Hz queda un "agujero", y lo que se
mide ya no es el pitido: es cuánto más hondo queda el agujero que las vecinas, y eso depende de cómo son las
frecuencias de alrededor (los ritmos rápidos), que cambian con el sueño. Es decir, puede salir "rojo" aunque el
pitido ya no esté.

Cómo se sale de dudas: se hace la MISMA medida en frecuencias de control, donde nunca hubo pitido (p. ej. 26 o 35 Hz).
    - Si la aguja separa las clases como las frecuencias de control -> lo que queda es la forma del EEG, no el pitido:
      la muesca ha funcionado y el niño se queda.
    - Si la aguja separa claramente MÁS que todas las de control -> aún queda algo del pitido: el niño sale del
      resultado principal.
Es como comprobar si una mancha en una foto es del objetivo de la cámara: si la misma "mancha" sale en cualquier
otro punto de la foto, no es del objetivo, es de la escena.
"""

import numpy as np
import pandas as pd

from tfm_comun.adaptador.disco import cargar_clips
from tfm_comun.adaptador.log_fft import valor_en
from tfm_comun.adaptador.parametros import FRECUENCIA_MAX_HZ, FRECUENCIA_MIN_HZ
from tfm_comun.adaptador.tramo import VECINAS_HZ
from tfm_comun.listo_red.fuerza_ponderada import fuerza_ponderada

MARGEN_AGUJA = 0.05          # la aguja puede separar hasta 0,05 más que la frecuencia de control que más separa
RANGO_CONTROL_HZ = (20, 37)  # controles en la misma zona del espectro que las agujas (beta y gamma baja)
UMBRAL_PITIDO = 0.1          # un control que ya sobresale de sus vecinas (mediana > 0,1 en log10, un 26 % más) tiene
                             # su propio pitido: no vale como control


def frecuencias_control(agujas_hz, rango_hz=RANGO_CONTROL_HZ, vecinas_hz=VECINAS_HZ):
    """Frecuencias de control: en la misma zona, sin aguja y sin ninguna aguja entre sus vecinas ni a ±1 Hz.

    Ejemplo: agujas [32] -> [20, 21, 22, 23, 24, 25, 26, 27, 28, 36, 37] (las de 29 a 35 tienen la aguja cerca).
    """
    agujas = [float(a) for a in agujas_hz]
    cerca = set(vecinas_hz) | {-1, 0, 1}
    candidatas = range(int(rango_hz[0]), int(rango_hz[1]) + 1)
    return [f for f in candidatas
            if all(abs(f + d - a) > 0.5 for a in agujas for d in cerca)
            and FRECUENCIA_MIN_HZ <= f + min(vecinas_hz) and f + max(vecinas_hz) <= FRECUENCIA_MAX_HZ]


def sobresale(lfft, fs, frecuencia_hz, vecinas_hz=VECINAS_HZ):
    """Lo mismo que mide F02.05 para una aguja, en cualquier frecuencia: el valor en esa frecuencia MENOS la media de
    sus vecinas (log10), en cada clip (media de sus pasos y canales con señal)."""
    return valor_en(lfft, fs, frecuencia_hz) - np.mean([valor_en(lfft, fs, frecuencia_hz + d) for d in vecinas_hz], axis=0)


def medir_paciente(clips_paciente, ruta_clips, fs, frecuencias_hz):
    """Tabla clip × frecuencia con 'sobresale' de cada frecuencia, leyendo los .npy de F02.05 (ya con la muesca).

    Parámetros:
        clips_paciente: filas de clips_<corpus>.csv de un paciente (con 'ruta_clips' y 'fila').
        ruta_clips: carpeta clips/ de F02.05. fs: Hz (256). frecuencias_hz: agujas y controles.
    Devuelve:
        DataFrame con el mismo índice que clips_paciente y una columna por frecuencia.
    """
    partes = []
    for ruta, grupo in clips_paciente.groupby('ruta_clips'):
        lfft = cargar_clips(ruta_clips / ruta, grupo['fila'].to_numpy())
        partes.append(pd.DataFrame({f: sobresale(lfft, fs, f) for f in frecuencias_hz}, index=grupo.index))
    return pd.concat(partes).reindex(clips_paciente.index)


def fuerza_por_frecuencia(medidas, etiqueta):
    """Fuerza (0,5-1) de cada frecuencia para separar las dos clases. Serie frecuencia -> fuerza."""
    return pd.Series({f: fuerza_ponderada(etiqueta, medidas[f].fillna(medidas[f].mean()))[1] for f in medidas.columns})


def controles_limpios(medidas, controles, umbral=UMBRAL_PITIDO):
    """Los controles que no tienen pitido propio: su 'sobresale' mediano no pasa de umbral."""
    return [f for f in controles if float(np.nanmedian(medidas[f])) <= umbral]


def veredicto(fuerza_aguja, fuerzas_control, margen=MARGEN_AGUJA):
    """True si la aguja no separa más que las frecuencias de control (la muesca ha funcionado)."""
    return bool(fuerza_aguja <= max(fuerzas_control) + margen)
