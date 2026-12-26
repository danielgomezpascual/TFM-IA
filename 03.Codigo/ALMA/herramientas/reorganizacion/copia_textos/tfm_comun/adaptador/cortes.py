"""Dónde se corta cada tramo en clips: la rejilla, el arranque del filtro y los clips cortos.

Motivo para cambiar: que cambie la regla para colocar los clips dentro de un tramo.

Imagen: fase_02/img/clips_cortos_relleno.png (un clip corto relleno con ceros, y por qué se vigila)

Cómo se colocan, en sencillo (como cortar una barra de pan en rebanadas iguales):
    1. De cada tramo solo se corta lo que sale en algún reparto (particiones o controles): sus TROZOS.
       Los trozos que se tocan se juntan en una "barra" seguida.
    2. Cada barra se corta en rebanadas de CLIP_S segundos SIN solape, empezando en su principio. Así una pieza de
       60 s de F02.03.TUSZ son 5 clips exactos de 12 s, y una de 5 min de F02.03.CHB, 5 clips de 60 s.
    3. Fuera los clips que tocan el ARRANQUE DEL FILTRO: los primeros segundos de cada EDF (F02.02), donde el filtro
       aún no se había "calentado". No se mueve la rejilla: se salta ese clip.
    4. La última rebanada, si es más corta: se guarda si tiene al menos MIN_SEGUNDOS_CLIP de señal y se rellena
       con ceros hasta CLIP_S (así una 🟩 absz (🔹) de 6 s es un clip de 12 s con 6 s de ceros). Si es más corta, fuera.
"""

import numpy as np
import pandas as pd

TOLERANCIA_S = 1e-6


def juntar_trozos(intervalos):
    """Junta los intervalos (desde_s, hasta_s) que se tocan o se solapan en barras seguidas, ordenadas.

    Ejemplo: [(0, 60), (60, 120), (300, 360)] -> [(0, 120), (300, 360)]
    """
    barras = []
    for desde, hasta in sorted((float(a), float(b)) for a, b in intervalos):
        if barras and desde <= barras[-1][1] + TOLERANCIA_S:
            barras[-1][1] = max(barras[-1][1], hasta)
        else:
            barras.append([desde, hasta])
    return [tuple(b) for b in barras]


def cortes_tramo(intervalos, duracion_s, inicio_en_edf_s, clip_s, descarte_inicio_s, min_segundos):
    """Los clips de un tramo: dónde empieza cada uno y cuántos segundos de señal real tiene.

    Parámetros:
        intervalos: trozos del tramo que salen en algún reparto, como pares (desde_s, hasta_s) DENTRO del tramo.
        duracion_s: lo que dura la señal guardada del tramo (su .npy).
        inicio_en_edf_s: segundo del EDF en el que empieza el tramo (para saber si toca el arranque del filtro).
        clip_s: duración del clip. descarte_inicio_s: segundos del principio del EDF que no valen (arranque).
        min_segundos: mínimo de señal real para guardar un clip corto.

    Devuelve:
        DataFrame con una fila por clip: 'desde_s' (dentro del tramo), 'hasta_s' (= desde_s + clip_s) y
        'segundos_validos' (clip_s, o menos si es un clip corto relleno).
    """
    fin_arranque = max(0.0, descarte_inicio_s - inicio_en_edf_s)
    filas = []
    for a, b in juntar_trozos(intervalos):
        b = min(b, duracion_s)
        desde = a
        while desde < b - TOLERANCIA_S:
            validos = min(clip_s, b - desde)
            if validos < min_segundos - TOLERANCIA_S:
                break
            if desde >= fin_arranque - TOLERANCIA_S:
                filas.append((round(desde, 3), round(desde + clip_s, 3), round(validos, 3)))
            desde += clip_s
    return pd.DataFrame(filas, columns=['desde_s', 'hasta_s', 'segundos_validos'])


def id_clip(id_tramo, desde_s):
    """Nombre único de un clip: el del tramo + el segundo dentro del tramo en ms (9 cifras).

    Ejemplo: id_clip('aaaaacrb_s001_t001_ictal_000097397', 12.0) -> 'aaaaacrb_s001_t001_ictal_000097397_000012000'
    """
    return f'{id_tramo}_{round(desde_s * 1000):09d}'


def cortar(senal, fs, cortes, clip_s):
    """Saca los clips de una señal (canales x muestras): array (clips, canales, clip_s × fs), con ceros de relleno.

    Parámetros:
        senal: matriz (16 x muestras) en µV, del tramo entero. cortes: la tabla de cortes_tramo().
    """
    largo = int(round(clip_s * fs))
    clips = np.zeros((len(cortes), senal.shape[0], largo), dtype=np.float32)
    for i, (desde, validos) in enumerate(zip(cortes.desde_s, cortes.segundos_validos)):
        a = int(round(desde * fs))
        n = min(int(round(validos * fs)), senal.shape[1] - a, largo)
        if n > 0:
            clips[i, :, :n] = senal[:, a:a + n]
    return clips
