"""Dónde se corta cada tramo en clips: la rejilla, el arranque del filtro y los clips cortos.

Motivo para cambiar: que cambie la regla para colocar los clips dentro de un tramo.

Imagen: fase_02_preparacion/img/clips_cortos_relleno.png (un clip corto relleno con ceros, y por qué se vigila)

Cómo se colocan, en sencillo (como cortar una barra de pan en rebanadas iguales):
    1. De cada tramo solo se corta lo que sale en algún reparto (particiones o controles): sus TROZOS.
       Los trozos que se tocan se juntan en una "barra" seguida.
    2. Cada barra se corta en rebanadas de CLIP_S segundos SIN solape, empezando en su principio. Así una pieza de
       60 s de F02.03.TUSZ son 5 clips exactos de 12 s, y una de 5 min de F02.03.CHB, 5 clips de 60 s.
    3. Fuera los clips que tocan el ARRANQUE DEL FILTRO: los primeros segundos de cada EDF (F02.02), donde el filtro
       aún no se había "calentado". No se mueve la rejilla: se salta ese clip.
    4. La última rebanada, si es más corta: se guarda si tiene al menos MIN_SEGUNDOS_CLIP de señal y se rellena
       con ceros hasta CLIP_S. Si es más corta, fuera.

Tramos ⚡ de 🏥 TUSZ (desde el 2026-12-10, cortes_crisis()): llevan contexto alrededor de la crisis (F02.01.TUSZ).
Se cortan con SOLAPE, un clip cada SALTO_CRISIS_S (2 s), y se quedan los que llevan al menos
MIN_SEGUNDOS_CRISIS_CLIP de crisis. Así la misma crisis sale al principio, en medio y al final del clip, mezclada con
EEG normal, como la verá la red en un fichero de verdad. Cada clip apunta cuántos segundos de crisis lleva.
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


def cortes_crisis(intervalos, duracion_s, inicio_en_edf_s, crisis_desde_s, crisis_hasta_s, clip_s, salto_s,
                  descarte_inicio_s, min_segundos, min_crisis_s):
    """Los clips de un tramo ⚡ con contexto: con solape (uno cada salto_s) y solo los que llevan bastante crisis.

    Parámetros (además de los de cortes_tramo):
        crisis_desde_s, crisis_hasta_s: dónde está la crisis DENTRO del tramo (F02.01.TUSZ).
        salto_s: cada cuántos segundos empieza un clip. min_crisis_s: segundos de crisis mínimos de un clip (si la
            crisis dura menos, basta con que el clip la lleve entera).
    Devuelve:
        DataFrame con 'desde_s', 'hasta_s', 'segundos_validos' y 'segundos_crisis' (segundos de crisis del clip).
    Ejemplo: tramo de 30 s con la crisis del segundo 12 al 18 y clips de 12 s cada 2 s -> clips que empiezan en
        2, 4, 6, 8, 10, 12, 14 y 16 (cada uno con 2 a 6 s de crisis, en distinta posición).
    """
    fin_arranque = max(0.0, descarte_inicio_s - inicio_en_edf_s)
    necesario = min(min_crisis_s, crisis_hasta_s - crisis_desde_s) - TOLERANCIA_S
    filas = []
    for a, b in juntar_trozos(intervalos):
        b = min(b, duracion_s)
        if b - a <= clip_s + TOLERANCIA_S:
            inicios = [a]                                          # tramo corto: un solo clip (con relleno)
        else:
            inicios = list(np.arange(a, b - clip_s + TOLERANCIA_S, salto_s))
            if inicios[-1] < b - clip_s - TOLERANCIA_S:
                inicios.append(b - clip_s)                         # que el final del tramo también quede cubierto
        for desde in inicios:
            validos = min(clip_s, b - desde)
            crisis = max(0.0, min(desde + validos, crisis_hasta_s) - max(desde, crisis_desde_s))
            if validos >= min_segundos - TOLERANCIA_S and desde >= fin_arranque - TOLERANCIA_S and crisis >= necesario:
                filas.append((round(desde, 3), round(desde + clip_s, 3), round(validos, 3), round(crisis, 3)))
    return pd.DataFrame(filas, columns=['desde_s', 'hasta_s', 'segundos_validos', 'segundos_crisis'])


def cortes_de(t, intervalos, duracion_s, corpus, clip_s, descarte_inicio_s, min_segundos):
    """Los clips de un tramo `t` (fila de senales_<corpus>.csv), con la regla que le toca.

    - Tramo ⚡ de un corpus con SALTO_CRISIS_S (🏥 TUSZ) que trae dónde está su crisis: cortes_crisis().
    - El resto: cortes_tramo(), sin solape. 'segundos_crisis' = todo el clip si es ⚡ (sin contexto) y 0 si no.
    """
    from tfm_comun.adaptador.parametros import SALTO_CRISIS_S, MIN_SEGUNDOS_CRISIS_CLIP
    desde_crisis = getattr(t, 'crisis_desde_s', np.nan)
    if t.clase == 'ictal' and corpus in SALTO_CRISIS_S and pd.notna(desde_crisis):
        return cortes_crisis(intervalos, duracion_s, t.inicio_s, float(desde_crisis), float(t.crisis_hasta_s), clip_s,
                             SALTO_CRISIS_S[corpus], descarte_inicio_s, min_segundos, MIN_SEGUNDOS_CRISIS_CLIP)
    cortes = cortes_tramo(intervalos, duracion_s, t.inicio_s, clip_s, descarte_inicio_s, min_segundos)
    cortes['segundos_crisis'] = cortes.segundos_validos if t.clase == 'ictal' else 0.0
    return cortes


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
