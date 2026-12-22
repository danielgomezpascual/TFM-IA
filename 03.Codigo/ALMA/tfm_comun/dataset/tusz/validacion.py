"""
Validación de 🏥 TUSZ: con qué se entrena y con qué se examina (F02.03.TUSZ).

Motivo para cambiar: que cambie cómo se reparte la señal de TUSZ entre entrenar y examinar.

En sencillo:
    Hay muchísima más señal 💤 interictal (normal) que ⚡ ictal (crisis). Si se entrena con todo, el modelo
    aprende que decir siempre "normal" casi nunca falla. Por eso:

        0. zonas_dudosas() y quitar_zonas(): antes de partir, se quita del 💤 lo que no es fiable aunque F02.01.TUSZ
           lo diera por bueno: los primeros segundos de cada fichero (el filtro causal de F02.02.TUSZ aún arranca)
           y lo que está a menos del margen de una crisis de OTRO fichero de la misma sesión (los ficheros de una
           sesión, los tokens, suelen ir seguidos). Al ⚡ solo se le quitan los primeros segundos del fichero.
        1. trocear(): el 💤 interictal se parte en piezas de PIEZA_S (1 min) para poder elegir una parte.
        2. elegir_equilibrado(): dentro de CADA paciente se eligen al azar (con semilla) tantos minutos de 💤
           como minutos de ⚡ tiene (VECES = 1). Así ningún paciente acapara el entrenamiento.
        3. pliegues_por_tipo(): los pacientes de 🔵 train + 🟡 dev se reparten en N_PLIEGUES grupos, cada
           paciente entero en uno, colocando primero a los que tienen los tipos de crisis más raros para que
           cada pliegue tenga de todo.
        4. pliegues_uno_fuera(): para un tipo con pocos pacientes (🟩 absz (🔹): 12 en train + dev), además, un
           pliegue por paciente ("dejar fuera uno"), para medir ese tipo paciente a paciente (2026-12-10).

    Para EXAMINAR no se elige nada: se usa todo el 💤, para que las falsas alarmas por hora sean las reales.

Imagen: fase_02_preparacion/tusz/img/entrenar_y_examinar.png y fase_02_preparacion/tusz/img/pliegues_por_paciente.png
"""

import numpy as np
import pandas as pd

PIEZA_S = 60        # tamaño de las piezas en que se trocea el 💤 interictal (s)
VECES = 1.0         # minutos de 💤 por cada minuto de ⚡ al entrenar (1 = equilibrado)
N_PLIEGUES = 5      # grupos de pacientes para la validación cruzada (train + dev)
SEMILLA = 42        # para que el sorteo salga siempre igual


def _restar(inicio, fin, prohibidos):
    """Trozos de [inicio, fin] que no tocan ningún intervalo de `prohibidos` (lista de (a, b))."""
    libres, cursor = [], inicio
    for a, b in sorted(prohibidos):
        if b <= cursor or a >= fin:
            continue
        if a > cursor:
            libres.append((cursor, a))
        cursor = max(cursor, b)
        if cursor >= fin:
            break
    if cursor < fin:
        libres.append((cursor, fin))
    return [(a, b) for a, b in libres if b - a > 0]


def _margen(margen, tipos):
    """Margen de cada crisis: un número igual para todas, o una función tipos -> márgenes (margenes.margenes_s)."""
    return np.asarray(margen(tipos), dtype=float) if callable(margen) else float(margen)


def zonas_dudosas(edfs, crisis, margen_antes_s, margen_despues_s, descarte_inicio_s):
    """Por fichero, los intervalos (segundos del fichero) en los que el 💤 interictal no es fiable.

    Dos motivos:
        1. Los primeros `descarte_inicio_s` segundos del fichero: F02.02.TUSZ lee 10 s de más antes de cada tramo
           para que el filtro causal arranque fuera, pero antes del segundo 0 no hay nada que leer. Esa señal de
           arranque solo la tendría el 💤 (que empieza en 0 en los ficheros sin crisis): la red lo notaría.
        2. Lo que está a menos de `margen_antes_s` / `margen_despues_s` de una crisis de OTRO fichero de la misma
           sesión. F02.01.TUSZ mira los márgenes dentro de cada fichero, pero los ficheros de una sesión (tokens
           t000, t001...) suelen ser una grabación cortada en trozos seguidos. Se supone, por prudencia, que van
           uno detrás de otro sin hueco: así se pierde algo de 💤, pero nunca se cuela señal de justo antes o
           justo después de una crisis.

    Parámetros:
        edfs: edfs_tusz.csv (F01.01.TUSZ): 'file' y 'edf_dur_s'.
        crisis: crisis_tusz.csv (F01.01.TUSZ): 'file', 'start', 'stop' y 'label' (TODAS, también las descartadas).
        margen_antes_s, margen_despues_s: un número (s) o una función que recibe los tipos ('label') y devuelve el
            margen de cada crisis (dataset/tusz/margenes.py: 1 min en 🟩 absz, 5 min el resto).
    Devuelve:
        dict {fichero: [(a, b), ...]} con los intervalos dudosos, en segundos del fichero.
    Ejemplo: t001 (300 s) con una crisis en el segundo 30 y t000 (300 s) justo antes -> en t000 son dudosos
        los últimos 270 s (300 s de margen antes de la crisis menos los 30 s que van en t001), y sus primeros 10 s.
    """
    e = edfs[['file', 'edf_dur_s']].copy()
    e['sesion'] = e.file.str.rsplit('_', n=1).str[0]
    e['token'] = e.file.str.rsplit('_t', n=1).str[1].astype(int)
    e = e.sort_values(['sesion', 'token'])
    e['desfase_s'] = e.groupby('sesion').edf_dur_s.cumsum() - e.edf_dur_s      # dónde empieza cada fichero en la sesión
    desfase = e.set_index('file').desfase_s
    c = crisis[crisis.file.isin(desfase.index)].copy()
    c['sesion'] = c.file.str.rsplit('_', n=1).str[0]
    c['a'] = c.file.map(desfase) + c.start - _margen(margen_antes_s, c.label)     # en segundos de la sesión
    c['b'] = c.file.map(desfase) + c.stop + _margen(margen_despues_s, c.label)
    prohibidos_sesion = c.groupby('sesion')[['a', 'b']].apply(lambda g: list(zip(g.a, g.b))).to_dict()
    zonas = {}
    for f in e.itertuples():
        propias = [(a - f.desfase_s, b - f.desfase_s) for a, b in prohibidos_sesion.get(f.sesion, [])
                   if b > f.desfase_s and a < f.desfase_s + f.edf_dur_s]
        zonas[f.file] = [(0.0, float(descarte_inicio_s))] + [(max(0.0, a), min(f.edf_dur_s, b)) for a, b in propias]
    return zonas


def quitar_zonas(tramos, zonas):
    """Quita de cada tramo los intervalos de `zonas` (zonas_dudosas). Un tramo puede quedar partido en varios trozos.

    Devuelve una fila por trozo que queda, con las columnas del tramo más 'desplazamiento_s' (segundos DENTRO del
    tramo en los que empieza el trozo); 'inicio_s', 'fin_s' y 'duracion_s' pasan a ser las del trozo.
    Ejemplo: un 💤 de 0 a 600 s con la zona (0, 10) -> un trozo de 10 a 600 s, con desplazamiento_s = 10.
    """
    filas = []
    for fila in tramos.itertuples(index=False):
        base = fila._asdict()
        for a, b in _restar(fila.inicio_s, fila.fin_s, zonas.get(fila.file, [])):
            filas.append({**base, 'inicio_s': a, 'fin_s': b, 'duracion_s': b - a, 'desplazamiento_s': a - fila.inicio_s})
    return pd.DataFrame(filas, columns=[*tramos.columns, 'desplazamiento_s'])


def trocear(tramos, pieza_s=PIEZA_S):
    """Parte cada tramo en piezas de pieza_s segundos (la última, más corta).

    Devuelve una fila por pieza con las columnas del tramo y, de la pieza: 'desde_s' y 'hasta_s' (segundos DENTRO
    del tramo), 'inicio_s' y 'fin_s' (segundos dentro del fichero EDF) y 'duracion_s'.
    Si los tramos traen 'desplazamiento_s' (de quitar_zonas), desde_s y hasta_s se cuentan desde el inicio del
    tramo ORIGINAL (el del .npy), no del trozo.
    Ejemplo: un tramo de 150 s -> piezas 0-60, 60-120 y 120-150.
    """
    filas = []
    for fila in tramos.itertuples(index=False):
        base = fila._asdict()
        desplazamiento = base.pop('desplazamiento_s', 0.0)
        for desde in np.arange(0, fila.duracion_s, pieza_s):
            hasta = min(desde + pieza_s, fila.duracion_s)
            filas.append({**base, 'desde_s': float(desplazamiento + desde), 'hasta_s': float(desplazamiento + hasta),
                          'inicio_s': fila.inicio_s + desde, 'fin_s': fila.inicio_s + hasta,
                          'duracion_s': hasta - desde})
    columnas = [c for c in tramos.columns if c != 'desplazamiento_s']
    return pd.DataFrame(filas, columns=[*columnas, 'desde_s', 'hasta_s'])


def elegir_equilibrado(piezas_interictal, segundos_ictal, veces=VECES, semilla=SEMILLA):
    """Máscara de las piezas 💤 elegidas para entrenar: en cada paciente, tantos segundos como veces × su ⚡.

    Parámetros:
        piezas_interictal: piezas de trocear(), con la columna 'patient'.
        segundos_ictal: Serie {paciente: segundos de ⚡ ictal}.
    Devuelve:
        Serie booleana con el mismo índice que piezas_interictal (True = se usa para entrenar).
    Ejemplo: un paciente con 3 min de ⚡ y 40 piezas de 1 min de 💤 -> se eligen 3 piezas al azar.
        Si tiene menos 💤 que ⚡, se cogen todas (paciente "corto").
    """
    rng = np.random.default_rng(semilla)
    elegidas = pd.Series(False, index=piezas_interictal.index)
    for paciente, grupo in piezas_interictal.groupby('patient', sort=True):
        objetivo = veces * segundos_ictal.get(paciente, 0)
        orden = grupo.index[rng.permutation(len(grupo))]
        acumulado_antes = grupo.loc[orden, 'duracion_s'].cumsum() - grupo.loc[orden, 'duracion_s']
        elegidas.loc[orden[acumulado_antes.to_numpy() < objetivo]] = True
    return elegidas


def pliegues_por_tipo(crisis, n_pliegues=N_PLIEGUES):
    """Pliegue (0, 1, 2...) de cada paciente, repartiendo los tipos de crisis lo más parejo posible.

    Parámetros:
        crisis: una fila por crisis, con 'patient' y 'tipo'.
    Regla (sin azar: sale siempre igual):
        1. Los tipos se ordenan de más raro a más común (por número de crisis).
        2. Cada paciente se fija en su tipo más raro. Se colocan primero los de tipos raros y, dentro, los de más crisis.
        3. Cada paciente va al pliegue que menos crisis tiene de ese tipo; si empatan, al que menos crisis tiene en total.
    Ejemplo: 5 pacientes con 🟩 absz (🔹) y 5 pliegues -> uno en cada pliegue, aunque tengan pocas crisis.
    """
    n = max(1, min(n_pliegues, crisis.patient.nunique()))
    rareza = {t: k for k, t in enumerate(crisis.tipo.value_counts().sort_values(kind='stable').index)}
    por_paciente = crisis.groupby('patient').agg(n_crisis=('tipo', 'size'),
                                                  tipo_raro=('tipo', lambda t: min(t, key=rareza.get)))
    por_paciente['rareza'] = por_paciente.tipo_raro.map(rareza)
    por_paciente = por_paciente.sort_values(['rareza', 'n_crisis'], ascending=[True, False], kind='stable')
    de_tipo = {k: {} for k in range(n)}
    total = [0] * n
    pliegue = {}
    for paciente, fila in por_paciente.iterrows():
        destino = min(range(n), key=lambda k: (de_tipo[k].get(fila.tipo_raro, 0), total[k], k))
        pliegue[paciente] = destino
        de_tipo[destino][fila.tipo_raro] = de_tipo[destino].get(fila.tipo_raro, 0) + 1
        total[destino] += fila.n_crisis
    return pd.Series(pliegue, name='pliegue').rename_axis('patient').sort_index()


def pliegues_uno_fuera(crisis, tipo):
    """Un pliegue por paciente que tiene crisis de `tipo` ("dejar fuera uno"): Serie {paciente: 0, 1, 2...}.

    Parámetros:
        crisis: una fila por crisis de 🔵 train + 🟡 dev, con 'patient' y 'tipo'.
    En sencillo: con solo 12 pacientes con 🟩 absz (🔹), 5 pliegues dan 5 cifras de 2-3 pacientes cada una. Dejando
    fuera a uno cada vez, hay una cifra por paciente: se ve en cuántos pacientes funciona, no solo el total.
    Se ordenan por nombre, sin azar.
    """
    pacientes = sorted(crisis.loc[crisis.tipo == tipo, 'patient'].unique())
    return pd.Series(range(len(pacientes)), index=pd.Index(pacientes, name='patient'), name=f'pliegue_{tipo}')
