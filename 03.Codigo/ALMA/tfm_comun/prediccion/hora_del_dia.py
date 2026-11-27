"""
Hora del día de los tramos de señal (🧒 CHB-MIT): sirve para comprobar que el ⏳ preictal y el 💤 interictal
cubren las mismas horas (día y noche).

Motivo para cambiar: que cambie cómo se mide la hora del día de un tramo o qué se considera "noche".

Por qué importa: si el ⏳ preictal cae casi siempre de noche (dormido) y el 💤 interictal de día (despierto),
un modelo puede aprender "dormido frente a despierto" en vez de "se acerca una crisis" (F01.03v.CHB: en chb01
el cambio que parecía preictal empezaba 10-40 min antes y era compatible con sueño profundo).

Respaldo: Schelter et al. (2006, Epilepsia 47:2058) vieron que las falsas predicciones dependen de la hora y
del ciclo sueño-vigilia (la mayoría, durante el sueño).

La hora es una aproximación del estado (dormido o despierto): un niño puede dormir la siesta o estar despierto
de noche. En una unidad de monitorización, la hora resultó ser un mal sustituto del estado de sueño antes de
la crisis (estudio de 2020, PMID 33338830). Por eso la comprobación con la propia señal (potencia delta, como
en F01.03v.CHB) se hará en F02.05.CHB.

En CHB-MIT la fecha de la cabecera es inventada, pero la HORA es la real (y el tiempo entre ficheros también).
"""

import numpy as np
import pandas as pd

UN_DIA_S = 24 * 3600

# Noche: de 22:00 a 7:00 (en horas). Es la franja que usa un estudio de niños en monitorización con vídeo-EEG
# (día = de 7:00 a 22:00; AES 2009, resumen 2.124), la población de CHB-MIT. No hay un estándar: es una elección.
NOCHE_DESDE_H = 22
NOCHE_HASTA_H = 7

# Paso con el que se recorre cada tramo para repartir su duración por horas del día
PASO_S = 60


def reloj_de_ficheros(ficheros):
    """Segundo del día (0-86.399) en que empieza cada EDF, sacado de la columna 'inicio' de edfs_chbmit.csv.

    Devuelve una Serie {file: segundo del día}.
    """
    inicio = pd.to_datetime(ficheros.inicio)
    segundos = inicio.dt.hour * 3600 + inicio.dt.minute * 60 + inicio.dt.second
    return pd.Series(segundos.to_numpy(), index=ficheros.file.to_numpy())


def hora_inicio(tramos, reloj):
    """Hora del día (decimal, 0-24) en que empieza cada tramo. reloj: salida de reloj_de_ficheros()."""
    return ((tramos.file.map(reloj) + tramos.inicio_s) % UN_DIA_S) / 3600


def es_noche(horas):
    """True si la hora (decimal, 0-24) cae de noche (NOCHE_DESDE_H a NOCHE_HASTA_H, cruzando la medianoche)."""
    horas = np.asarray(horas)
    return (horas >= NOCHE_DESDE_H) | (horas < NOCHE_HASTA_H)


def minutos_por_hora(tramos, reloj, paso_s=PASO_S):
    """Reparte la duración de los tramos por hora del día.

    Recorre cada tramo de paso_s en paso_s segundos y cuenta en qué hora cae cada paso.

    Devuelve un DataFrame con una fila por tramo (mismo índice que tramos) y 24 columnas (0-23):
    los minutos de ese tramo que caen en cada hora del día.
    """
    resultado = np.zeros((len(tramos), 24))
    inicio_dia = (tramos.file.map(reloj) + tramos.inicio_s).to_numpy()
    for i, (t0, dur) in enumerate(zip(inicio_dia, tramos.duracion_s.to_numpy())):
        pasos = np.arange(0, dur, paso_s)
        horas = (((t0 + pasos) % UN_DIA_S) // 3600).astype(int)
        trozo = np.minimum(paso_s, dur - pasos) / 60
        np.add.at(resultado[i], horas, trozo)
    return pd.DataFrame(resultado, index=tramos.index, columns=range(24))


def fraccion_noche(tramos, reloj, por=('patient', 'clase')):
    """Parte de la duración que cae de noche, por grupo (por defecto, por paciente y clase). 0 = todo de día, 1 = todo de noche."""
    minutos = minutos_por_hora(tramos, reloj)
    noche = minutos[[h for h in range(24) if es_noche(h)]].sum(axis=1)
    total = minutos.sum(axis=1)
    claves = [tramos[c] for c in por]
    return (noche.groupby(claves).sum() / total.groupby(claves).sum()).rename('fraccion_noche')


# Semáforo de la diferencia de noche entre ⏳ preictal y 💤 interictal de un paciente (en tanto por uno).
# Umbrales PROPIOS del TFM (no salen de ningún paper): una guía para decidir dónde mirar con más cuidado.
# Ej.: 0,66 de noche en el preictal y 0,45 en el interictal -> diferencia 0,21 -> 🟡
DIFERENCIA_NOCHE_AVISO = 0.15     # desde aquí, 🟡 vigilar
DIFERENCIA_NOCHE_RIESGO = 0.30    # desde aquí, 🔴 riesgo de que el modelo aprenda el sueño


def semaforo_noche(diferencia):
    """🟢 / 🟡 / 🔴 según cuánto se separan la parte de noche del ⏳ preictal y del 💤 interictal (valor absoluto).
    ⚪ si no se puede calcular (falta una de las dos clases)."""
    if pd.isna(diferencia):
        return '⚪'
    diferencia = abs(diferencia)
    if diferencia >= DIFERENCIA_NOCHE_RIESGO:
        return '🔴'
    if diferencia >= DIFERENCIA_NOCHE_AVISO:
        return '🟡'
    return '🟢'



def emparejado_por_franja(minutos_pre, minutos_inter, franja_de_hora, veces=1.0):
    """Simula el 💤 interictal elegido con las mismas franjas del día (p. ej. día y noche) que el ⏳ preictal.

    Por qué por franjas y no hora a hora: en CHB-MIT cada paciente tiene solo uno o pocos días grabados y el 💤
    tiene que estar a más de 2 h de cualquier crisis, así que en muchas de las horas en las que cae el ⏳ no hay
    nada de 💤. Hora a hora casi nunca se puede emparejar; por franjas, sí.

    En cada franja se toman min(💤 disponible en la franja, veces × ⏳ en la franja) minutos de 💤: si no hay
    bastante, se toma todo el que hay (y la franja queda "corta").

    Parámetros:
        minutos_pre, minutos_inter: minutos de cada clase en cada hora del día (24 valores, de 0 a 23).
        franja_de_hora: 24 etiquetas, la franja de cada hora (p. ej. 'noche' / 'día').
        veces: cuántas veces más 💤 que ⏳ se quiere (1 = el mismo tiempo de cada clase).

    Devuelve:
        (Serie con los minutos de 💤 elegidos en cada franja, nº de franjas sin bastante 💤)
    """
    pre = pd.Series(np.asarray(minutos_pre, dtype=float)).groupby(np.asarray(franja_de_hora)).sum()
    inter = pd.Series(np.asarray(minutos_inter, dtype=float)).groupby(np.asarray(franja_de_hora)).sum()
    objetivo = veces * pre
    elegido = np.minimum(inter, objetivo)
    return elegido, int(((inter + 1e-9) < objetivo).sum())


def veces_maximas_emparejado(minutos_pre, minutos_inter, franja_de_hora):
    """Cuántas veces más 💤 que ⏳ se puede tomar con las mismas franjas del día (lo limita la franja con menos 💤)."""
    pre = pd.Series(np.asarray(minutos_pre, dtype=float)).groupby(np.asarray(franja_de_hora)).sum()
    inter = pd.Series(np.asarray(minutos_inter, dtype=float)).groupby(np.asarray(franja_de_hora)).sum()
    con_pre = pre > 0
    return float((inter[con_pre] / pre[con_pre]).min()) if con_pre.any() else np.nan
