"""
De los minutos de un niño a lo que había ANTES de cada clip.

Motivo para cambiar: que cambie cómo se resume el pasado de un clip.

Solo cuentan los minutos que han ACABADO cuando empieza el clip: nada del futuro ni del propio clip. Si la ventana cae en un
hueco sin grabar, se usan los minutos que haya. Cuántos había se apunta aparte, para el control de la historia.
"""

import warnings

import numpy as np

from tfm_comun.prediccion.contexto_largo import parametros as P


def historia_de_clips(minutos, t_clips):
    """Lo que había antes de cada clip de un niño.

    Parámetros:
        minutos: salida de almacen.leer_nino(). t_clips: segundo del niño en que empieza cada clip.
    Devuelve un diccionario con una fila por clip:
        n (clips, 3): minutos grabados en los últimos 10, 30 y 60.
        nivel_corto, nivel_largo (clips, 80): la media de los últimos 10 y 30 min. nivel_normal: la mediana de la última hora.
        sueno_corto, sueno_largo, sueno_normal (clips, 3); sueno_mueve (clips, 3): cuánto varía en los últimos 30 min.
        Sin ningún minuto en la ventana: NaN.
    """
    inicio, t_clips = minutos['t_s'], np.asarray(t_clips, dtype=float)
    hasta = np.searchsorted(inicio + P.MINUTO_S, t_clips + 1e-3, side='right')
    # Los últimos 10 (30, 60) minutos de la rejilla que ya han acabado. El margen de casi un minuto hace que sean SIEMPRE 10,
    # empiece el clip donde empiece. Sin él, un clip en minuto exacto tendría 10 y otro 9, y eso delataba la clase.
    desde = np.stack([np.searchsorted(inicio, t_clips - 60 * v - P.MINUTO_S + 1e-3) for v in P.VENTANAS_MIN], axis=1)
    salida = {'n': (hasta[:, None] - desde).clip(min=0).astype(np.float32)}
    resumen = {'corto': (0, np.nanmean), 'largo': (1, np.nanmean), 'normal': (2, np.nanmedian)}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', category=RuntimeWarning)       # canales sin señal: todo NaN
        for que in ('nivel', 'sueno'):
            x = minutos[que]
            for nombre, (k, cuenta) in resumen.items():
                filas = np.full((len(t_clips), x.shape[1]), np.nan, dtype=np.float32)
                for i, (a, b) in enumerate(zip(desde[:, k], hasta)):
                    if b > a:
                        filas[i] = cuenta(x[a:b], axis=0)
                salida[f'{que}_{nombre}'] = filas
        mueve = np.full((len(t_clips), minutos['sueno'].shape[1]), np.nan, dtype=np.float32)
        for i, (a, b) in enumerate(zip(desde[:, 1], hasta)):
            if b > a:
                mueve[i] = np.nanstd(minutos['sueno'][a:b], axis=0)
    salida['sueno_mueve'] = mueve
    return salida


def historia_de_todos(clips, minutos_de, progreso=None):
    """La historia de los clips de todos los niños, en el orden de `clips` (columnas patient y t_s).

    minutos_de: función {niño -> minutos} (almacen.leer_nino). Se lee un niño cada vez.
    """
    salida = None
    grupos = clips.reset_index(drop=True).groupby('patient').indices
    for nino, filas in (grupos.items() if progreso is None else progreso(grupos.items(), desc='niños')):
        h = historia_de_clips(minutos_de(nino), clips.t_s.to_numpy()[filas])
        if salida is None:
            salida = {k: np.full((len(clips), v.shape[1]), np.nan, dtype=np.float32) for k, v in h.items()}
        for k, v in h.items():
            salida[k][filas] = v
    return salida
