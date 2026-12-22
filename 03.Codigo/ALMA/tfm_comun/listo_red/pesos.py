"""Peso de cada clip al entrenar: en cada paciente, la clase positiva y el 💤 pesan lo mismo.

Motivo para cambiar: que cambie la regla de los pesos.

Imagen: fase_02_preparacion/tusz/img/pesos_por_paciente.png

En sencillo: si un paciente trae 700 clips de crisis y 20 de 💤, la red puede aprender "este paciente = crisis"
(reconoce su EEG, su equipo, su forma de cabeza...) en vez de "esto es una crisis". Es el ATAJO DEL PACIENTE.
La regla: dentro de cada paciente, las dos clases suman el mismo peso (el de la clase más pequeña).

    paciente con 700 ⚡ y 20 💤  ->  cada ⚡ pesa 20/700 = 0,03 y cada 💤 pesa 1   (las dos clases suman 20)
    paciente con 50 ⚡ y 50 💤   ->  todos pesan 1
    paciente con 90 ⚡ y 0 💤    ->  todos pesan 0 (no hay con qué compararlo; se queda en el fichero para
                                     probar en la Fase 3 la variante "sin pesos")

Así, "saber quién es el paciente" no ayuda nada a acertar la clase. En 🧒 CHB-MIT se hace lo mismo dentro de cada
ronda de cada niño (cada ronda entrena su propio modelo). Al final se reescalan los pesos para que la
media de los clips que entrenan sea 1 (la red aprende al mismo ritmo que sin pesos).
"""

import numpy as np

MOTIVO_UNA_CLASE = 'paciente con una sola clase (peso 0)'


def peso_por_segundos_crisis(reparto, clase_positiva, clip_s, filas):
    """Columna 'peso_base': lo que vale cada clip ANTES de igualar pacientes (1 = un clip sin solape).

    En sencillo: en 🏥 TUSZ cada crisis se corta en clips que se pisan (uno cada 2 s, F02.05). Una crisis de 60 s
    sale en ~30 clips en vez de 5: si cada clip pesara 1, contaría 6 veces más que antes solo por el solape. La regla:
    cada crisis pesa lo que sus segundos (duración / clip_s: 60 s -> 5) y ese peso se reparte entre sus clips según
    los segundos de crisis que lleva cada uno. El 💤 (sin solape) vale 1.

        crisis de 60 s, clips de 12 s, 30 clips con 2-12 s de crisis  ->  sus 30 clips suman 5; el de 12 s pesa más
        que el de 2 s (lleva más crisis)

    Parámetros:
        reparto: con 'clase', 'id_tramo' (un tramo ⚡ = una crisis), 'crisis_desde_s', 'crisis_hasta_s' y 'segundos_crisis'.
        filas: máscara de las filas que entrenan (entre ellas se reparte el peso de cada crisis).
    Devuelve:
        Copia con 'peso_base' (1 si falta la información de la crisis: 🧒 CHB-MIT o un reparto de antes).
    """
    reparto = reparto.copy()
    reparto['peso_base'] = 1.0
    columnas = ['crisis_desde_s', 'crisis_hasta_s', 'segundos_crisis']
    if not all(c in reparto for c in columnas):
        return reparto
    ictal = reparto[filas & (reparto.clase == clase_positiva) & reparto[columnas].notna().all(axis=1)]
    if ictal.empty:
        return reparto
    duracion = (ictal.crisis_hasta_s - ictal.crisis_desde_s).clip(lower=0)
    suma = ictal.groupby('id_tramo').segundos_crisis.transform('sum')
    reparto.loc[ictal.index, 'peso_base'] = (duracion / clip_s) * ictal.segundos_crisis / suma.where(suma > 0)
    reparto['peso_base'] = reparto['peso_base'].fillna(0.0)
    return reparto


def pesos_por_paciente(reparto, clase_positiva, grupos=('split', 'patient'), normalizar_por=('split',),
                       columna_base=None):
    """Columna 'peso_entreno' (0 en lo que no se entrena) con la regla de arriba.

    Parámetros:
        reparto: con 'entrenar', 'clase', 'motivo' y las columnas de grupos.
        grupos: dentro de qué se igualan las dos clases. 🏥 TUSZ: ('split', 'patient'), cada paciente de cada partición.
            🧒 CHB-MIT: ('esquema', 'patient', 'ronda'), cada modelo que se entrena (un niño, una ronda).
        normalizar_por: dónde se reescala para que la media sea 1 (🏥 TUSZ: cada partición; 🧒 CHB-MIT: cada ronda).
        columna_base: None = cada clip cuenta 1. 'peso_base' = cada clip cuenta lo que dice esa columna
            (peso_por_segundos_crisis): la regla es la misma, pero con "cantidad" en vez de "número de clips".
    Devuelve:
        Copia del reparto con 'peso_entreno'; a los grupos con una sola clase se les apunta el motivo.
    """
    grupos, normalizar_por = list(grupos), list(normalizar_por)
    reparto = reparto.copy()
    reparto['peso_entreno'] = 0.0
    entreno = reparto[reparto.entrenar]
    base = np.ones(len(entreno)) if columna_base is None else entreno[columna_base].to_numpy(dtype=float)
    cuenta = entreno.assign(_base=base).groupby([*grupos, 'clase'])._base.sum().unstack(fill_value=0)
    for c in [clase_positiva, 'interictal']:
        if c not in cuenta:
            cuenta[c] = 0
    menor = cuenta[[clase_positiva, 'interictal']].min(axis=1)
    claves = list(entreno[grupos].itertuples(index=False, name=None))
    n_clase = np.where(entreno.clase == clase_positiva,
                       cuenta[clase_positiva].reindex(claves).to_numpy(), cuenta['interictal'].reindex(claves).to_numpy())
    peso = base * menor.reindex(claves).to_numpy() / np.where(n_clase > 0, n_clase, 1)
    reparto.loc[entreno.index, 'peso_entreno'] = peso

    # Pacientes con una sola clase: peso 0 y motivo
    una_clase = entreno.index[menor.reindex(claves).to_numpy() == 0]
    reparto.loc[una_clase, 'motivo'] = MOTIVO_UNA_CLASE

    # Media 1 en lo que entrena de verdad, en cada grupo de normalizar_por
    for _, filas in reparto[reparto.peso_entreno > 0].groupby(normalizar_por):
        reparto.loc[filas.index, 'peso_entreno'] = filas.peso_entreno / filas.peso_entreno.mean()
    return reparto


def suma_por_paciente(reparto, clase_positiva, columna_peso='peso_entreno', grupos=('split', 'patient')):
    """Peso total de cada clase en cada grupo (lo que "vota" cada paciente, o cada ronda, al entrenar)."""
    entreno = reparto[reparto.entrenar]
    return entreno.groupby([*grupos, 'clase'])[columna_peso].sum().unstack(fill_value=0)
