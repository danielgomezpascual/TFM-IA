"""
Crisis líderes y tiempo interictal en la línea de tiempo de cada paciente (🧒 CHB-MIT).

Motivo para cambiar: que cambie cómo se decide si una crisis sirve para predecir o cuánto interictal hay.
Los umbrales están en umbrales_chbmit.py; aquí solo las cuentas.

Los tramos de señal (💤 interictal y ⏳ preictal partido por fichero) los usa F02.01.CHB.

Trabaja con las tablas de F01.01.CHB:
    ficheros: una fila por EDF con patient, file, t_inicio_s, t_fin_s (edfs_chbmit.csv).
    crisis:   una fila por crisis con patient, t_inicio_s, t_fin_s, intervalo_previo_s (crisis_chbmit.csv).
Todo en segundos de la línea de tiempo del paciente (desde el inicio de su primer fichero).
"""

import numpy as np
import pandas as pd


def grabado_entre(ficheros_paciente, desde, hasta):
    """Segundos GRABADOS entre dos instantes de la línea de tiempo de un paciente (sin contar los huecos)."""
    if hasta <= desde:
        return 0.0
    solape = (ficheros_paciente.t_fin_s.clip(upper=hasta) - ficheros_paciente.t_inicio_s.clip(lower=desde)).clip(lower=0)
    return float(solape.sum())


def cobertura_preictal(crisis, ficheros, sop_s, sph_s):
    """Proporción del ⏳ preictal de cada crisis que está grabada (0 = todo en un hueco, 1 = todo grabado).

    El preictal de una crisis va de (inicio - SPH - SOP) a (inicio - SPH). Si cae antes del primer fichero
    o en un hueco sin grabar, no hay señal con la que aprender.

    Devuelve una Serie alineada con crisis.
    """
    valores = []
    for c in crisis.itertuples():
        f = ficheros[ficheros.patient == c.patient]
        fin = c.t_inicio_s - sph_s
        valores.append(grabado_entre(f, fin - sop_s, fin) / sop_s)
    return pd.Series(valores, index=crisis.index)


def es_lider(crisis, umbral_s):
    """True si la crisis no tiene otra crisis en los umbral_s segundos anteriores (la primera del paciente, siempre)."""
    return crisis.intervalo_previo_s.isna() | (crisis.intervalo_previo_s >= umbral_s)


def tramos_interictales(ficheros, crisis, margen_s, excluir=()):
    """Trozos de señal grabada a más de margen_s de cualquier crisis (antes y después): el 💤 interictal.

    Parámetros:
        ficheros, crisis: tablas de F01.01.CHB.
        margen_s: distancia mínima a cualquier crisis.
        excluir: ficheros que no se pueden usar (p. ej. los que no salen en el resumen: no se sabe si tienen crisis).

    Devuelve:
        DataFrame con una fila por trozo: patient, file, t_inicio_s / t_fin_s (línea de tiempo del paciente),
        inicio_s / fin_s (segundos dentro de su fichero) y duracion_s. Ordenado en el tiempo.
    """
    filas = []
    usables = ficheros[~ficheros.file.isin(set(excluir))]
    for paciente, f in usables.groupby('patient'):
        c = crisis[crisis.patient == paciente]
        prohibido = sorted(zip(c.t_inicio_s - margen_s, c.t_fin_s + margen_s))
        for fila in f.itertuples():
            tramos = [(fila.t_inicio_s, fila.t_fin_s)]
            for p_ini, p_fin in prohibido:
                nuevos = []
                for a, b in tramos:
                    if p_fin <= a or p_ini >= b:
                        nuevos.append((a, b))
                        continue
                    if a < p_ini:
                        nuevos.append((a, p_ini))
                    if p_fin < b:
                        nuevos.append((p_fin, b))
                tramos = nuevos
            for a, b in tramos:
                filas.append({'patient': paciente, 'file': fila.file, 't_inicio_s': a, 't_fin_s': b,
                              'inicio_s': a - fila.t_inicio_s, 'fin_s': b - fila.t_inicio_s, 'duracion_s': b - a})
    columnas = ['patient', 'file', 't_inicio_s', 't_fin_s', 'inicio_s', 'fin_s', 'duracion_s']
    return pd.DataFrame(filas, columns=columnas).sort_values(['patient', 't_inicio_s']).reset_index(drop=True)


def tramos_preictales(crisis_utiles, ficheros, sop_s, sph_s):
    """Trozos de ⏳ preictal de cada crisis útil, partidos por fichero (🧒 CHB-MIT).

    El preictal de una crisis va de (inicio - SPH - SOP) a (inicio - SPH) en la línea de tiempo del paciente.
    Como los ficheros duran ~1 h y el preictal 30 min, a menudo empieza en un fichero y acaba en el siguiente:
    aquí se parte en un trozo por fichero y se quitan los huecos sin grabar (no hay señal que usar).

    Parámetros:
        crisis_utiles: crisis que sirven (columna util de F01.02.CHB), con patient, file, t_inicio_s y pliegue.
        ficheros: EDF que se pueden usar (con los 16 canales comunes), con patient, file, t_inicio_s, t_fin_s.
        sop_s, sph_s: duración del preictal y antelación mínima del aviso (umbrales_chbmit.py).

    Devuelve:
        DataFrame con una fila por trozo: patient, file (donde está el trozo), crisis_id (fichero de la crisis y
        su nº dentro de él, p. ej. 'chb01_03_c1'), pliegue, t_inicio_s / t_fin_s (línea de tiempo del paciente),
        inicio_s / fin_s (segundos dentro de su fichero), duracion_s y t_crisis_s (inicio de su crisis, en la
        línea de tiempo). Ordenado en el tiempo.
    """
    filas = []
    for c in crisis_utiles.itertuples():
        fin = c.t_inicio_s - sph_s
        ini = fin - sop_s
        f = ficheros[(ficheros.patient == c.patient) & (ficheros.t_fin_s > ini) & (ficheros.t_inicio_s < fin)]
        for fila in f.itertuples():
            a, b = max(ini, fila.t_inicio_s), min(fin, fila.t_fin_s)
            filas.append({'patient': c.patient, 'file': fila.file, 'crisis_id': f'{c.file}_c{int(c.n_en_fichero)}',
                          'pliegue': c.pliegue, 't_inicio_s': a, 't_fin_s': b,
                          'inicio_s': a - fila.t_inicio_s, 'fin_s': b - fila.t_inicio_s, 'duracion_s': b - a,
                          't_crisis_s': c.t_inicio_s})
    columnas = ['patient', 'file', 'crisis_id', 'pliegue', 't_inicio_s', 't_fin_s', 'inicio_s', 'fin_s',
                'duracion_s', 't_crisis_s']
    return pd.DataFrame(filas, columns=columnas).sort_values(['patient', 't_inicio_s']).reset_index(drop=True)


def horas_interictales(ficheros, crisis, margen_s, excluir=()):
    """Horas de 💤 interictal de cada paciente (suma de tramos_interictales). Serie {paciente: horas}."""
    tramos = tramos_interictales(ficheros, crisis, margen_s, excluir)
    horas = tramos.groupby('patient').duracion_s.sum() / 3600
    return horas.reindex(sorted(ficheros.patient.unique()), fill_value=0.0).rename('horas_interictales')


def asignar_pliegues(crisis_utiles, tramos):
    """Pliegues para dejar fuera una crisis cada vez, en BLOQUES DE TIEMPO (sin fugas entre entrenamiento y examen).

    Por paciente, con N crisis útiles:
        - cada crisis útil es un pliegue (0, 1... N-1), en orden de tiempo;
        - su 💤 interictal se parte en N bloques SEGUIDOS en el tiempo y con las mismas horas, y el bloque k va
          al pliegue k. Así, en el examen del pliegue k nunca hay interictal pegado (minutos antes o después)
          a interictal de entrenamiento, como pasaría si se repartiera al azar (Truong 2018 lo repartía al
          azar; Zheng 2025 y Shafiezadeh 2023 muestran que eso infla los resultados).

    Devuelve (crisis_utiles con la columna 'pliegue', tramos con la columna 'pliegue'). Un tramo que cruza
    la frontera entre dos bloques se parte en dos.
    """
    crisis_utiles = crisis_utiles.sort_values(['patient', 't_inicio_s']).copy()
    crisis_utiles['pliegue'] = crisis_utiles.groupby('patient').cumcount()
    filas = []
    for paciente, t in tramos.groupby('patient'):
        n = int((crisis_utiles.patient == paciente).sum())
        if n == 0:
            continue
        total = t.duracion_s.sum()
        fronteras = [total * k / n for k in range(1, n)]
        acumulado = 0.0
        for fila in t.itertuples():
            a, b = fila.t_inicio_s, fila.t_fin_s
            while a < b:
                k = sum(acumulado >= f - 1e-9 for f in fronteras)
                hasta_frontera = (fronteras[k] - acumulado) if k < len(fronteras) else np.inf
                corte = min(b, a + hasta_frontera)
                desfase = fila.t_inicio_s - fila.inicio_s
                filas.append({'patient': paciente, 'file': fila.file, 't_inicio_s': a, 't_fin_s': corte,
                              'inicio_s': a - desfase, 'fin_s': corte - desfase, 'duracion_s': corte - a,
                              'pliegue': k})
                acumulado += corte - a
                a = corte
    tramos_pliegue = pd.DataFrame(filas, columns=list(tramos.columns) + ['pliegue'])
    return crisis_utiles, tramos_pliegue


def lideres_por_umbral(crisis, umbrales_min, cobertura_minima):
    """Tabla paciente x umbral con el nº de crisis líderes que tienen el preictal grabado.

    crisis tiene que traer la columna 'cobertura_preictal'.
    """
    columnas = {}
    for minutos in umbrales_min:
        valida = es_lider(crisis, minutos * 60) & (crisis.cobertura_preictal >= cobertura_minima)
        columnas[f'{minutos} min'] = valida.groupby(crisis.patient).sum()
    return pd.DataFrame(columnas).fillna(0).astype(int)


def separar_racimos(crisis, umbral_s):
    """Nº de racimo de cada crisis: las crisis a menos de umbral_s de la anterior se juntan con ella.

    Devuelve una Serie con el número de racimo dentro de su paciente (0, 1, 2...). La crisis líder de cada racimo
    es la primera.
    """
    nuevo = es_lider(crisis, umbral_s).astype(int)
    return nuevo.groupby(crisis.patient).cumsum() - 1
