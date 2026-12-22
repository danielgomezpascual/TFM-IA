"""El progreso del bucle del adaptador (F02.05): qué tramos están hechos, para seguir donde se quedó si se para.

Motivo para cambiar: que cambie cómo se apunta o se lee el progreso.

    progreso_<corpus>.csv: una fila por clip guardado, y una fila con fila = -1 por cada tramo que no dio ningún clip.

Por qué hace falta este módulo: al añadir filas a un CSV que ya existe (mode='a'), pandas escribe las columnas en el
orden de la tabla que se añade, sin mirar la cabecera del fichero. Si dos tablas traen las columnas en otro orden (un
tramo sin clips trae menos columnas), los valores se descolocan. Aquí cada fila se coloca SIEMPRE en el orden de la
cabecera del fichero. leer_progreso() también arregla las filas descolocadas de la primera versión (2026-11-27).
"""

import pandas as pd

COLUMNAS = ['desde_s', 'hasta_s', 'segundos_validos', 'id_tramo', 'patient', 'file', 'split', 'clase', 'tipo', 'grupo',
            'id_clip', 'ruta_clips', 'fila', 'relleno', 'pico_uv', 'encima_umbral', 'plano', 'aguja_antes', 'aguja_despues',
            'segundos_crisis', 'dudoso']


def apuntar_progreso(ruta, filas):
    """Añade las filas de un tramo al final de progreso_<corpus>.csv, con las columnas en el orden de su cabecera."""
    if ruta.exists():
        columnas = list(pd.read_csv(ruta, nrows=0).columns)
        nuevas = [c for c in COLUMNAS if c not in columnas]
        if nuevas:                       # un progreso de antes, sin las columnas nuevas: se añaden (vacías) una vez
            pd.read_csv(ruta, low_memory=False).reindex(columns=columnas + nuevas).to_csv(ruta, index=False)
            columnas += nuevas
        filas.reindex(columns=columnas).to_csv(ruta, mode='a', header=False, index=False)
    else:
        filas.reindex(columns=COLUMNAS).to_csv(ruta, index=False)


def leer_progreso(ruta):
    """Lee progreso_<corpus>.csv y lo separa en clips y tramos sin clips.

    Devuelve:
        (clips, vacios):
            clips: una fila por clip, sin repetidos, con los tipos bien puestos (números, True/False).
            vacios: conjunto con los id_tramo que no dieron ningún clip.
    Arreglo de la primera versión: allí las filas de los tramos vacíos quedaban descolocadas (su id_tramo caía en la
    columna desde_s). Se reconocen porque desde_s no es un número.
    """
    if not ruta.exists():
        return pd.DataFrame(columns=COLUMNAS), set()
    progreso = pd.read_csv(ruta, low_memory=False)
    numero = pd.to_numeric(progreso.desde_s, errors='coerce')
    vacias = progreso[numero.isna()]
    vacios = set(vacias.desde_s.where(vacias.desde_s.notna(), vacias.id_tramo).dropna().astype(str))
    clips = progreso[numero.notna()].copy()
    for columna in ['desde_s', 'hasta_s', 'segundos_validos', 'pico_uv', 'aguja_antes', 'aguja_despues', 'segundos_crisis']:
        if columna in clips:
            clips[columna] = pd.to_numeric(clips[columna], errors='coerce')
    for columna in ['relleno', 'encima_umbral', 'plano', 'dudoso']:
        if columna in clips:
            clips[columna] = clips[columna].astype(str).str.strip().str.lower().eq('true')
    clips['fila'] = pd.to_numeric(clips.fila).astype(int)
    clips = clips.drop_duplicates(['id_tramo', 'fila'], keep='last').reset_index(drop=True)
    return clips, vacios - set(clips.id_tramo)
