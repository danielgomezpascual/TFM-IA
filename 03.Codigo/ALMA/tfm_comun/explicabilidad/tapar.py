"""Tapar trozos del EEG y ver cuánto baja la nota (oclusión, idea de Tang 2022). Vale para cualquier modelo.

Motivo para cambiar: que cambie qué trozos se tapan o cómo se resume lo que baja la nota.

En sencillo: es como tapar partes de una foto con el dedo. Si al tapar la cara ya no reconoces a la persona, te fijabas en la
cara. Aquí se tapa el EEG con calma del MISMO paciente y del mismo canal. Si la nota baja, el modelo se fijaba ahí.

Por qué con calma y no con ceros: un EEG plano no existe en la vida real y el modelo podría reaccionar a lo raro que es.
Por qué no casilla a casilla: una crisis ocupa muchos canales y segundos. Si se tapa una sola casilla, el modelo la ve por las
demás y la nota casi no se mueve. Por eso el mapa se hace tapando la mitad al azar, muchas veces, y repartiendo después la
bajada entre las casillas que estaban tapadas cada vez.

    plantillas()  -> trozos grandes: un canal entero, un segundo entero, una zona o todo.
    aplicar()     -> los clips con esos trozos tapados.
    explicar()    -> el mapa canal x segundo y cuánto baja la nota al tapar cada trozo grande.
    fiabilidad()  -> tapar lo más importante, ¿baja más que tapar lo mismo al azar?
"""

import numpy as np

from tfm_comun.explicabilidad import parametros as P


def plantillas(n_canales, segundos, zonas=None):
    """{qué: máscaras (n, canales, segundos)}. True = tapado."""
    zonas = P.ZONAS if zonas is None else zonas
    por_canal = np.repeat(np.eye(n_canales, dtype=bool)[:, :, None], segundos, axis=2)
    por_segundo = np.repeat(np.eye(segundos, dtype=bool)[:, None, :], n_canales, axis=1)
    por_zona = np.stack([por_canal[list(canales)].any(axis=0) for canales in zonas.values()])
    return {'canal': por_canal, 'segundo': por_segundo, 'zona': por_zona, 'todo': np.ones((1, n_canales, segundos), bool)}


def aplicar(clip, relleno, mascaras, fs):
    """Los clips tapados: (n, canales, muestras). clip y relleno: (canales, muestras)."""
    donde = np.repeat(np.asarray(mascaras, bool), int(fs), axis=2)
    return np.where(donde, relleno[None], clip[None]).astype(np.float32)


def _repartir(tapadas, bajada):
    """Reparte la bajada de cada sorteo entre sus casillas tapadas (regresión lineal con freno). (casillas, partes)."""
    x = tapadas.reshape(len(tapadas), -1).astype(float)
    x, y = x - x.mean(axis=0), bajada - bajada.mean(axis=0)
    return np.linalg.solve(x.T @ x + P.FRENO * np.eye(x.shape[1]), x.T @ y)


def explicar(puntuar, clip, rellenos, fs, zonas=None, semilla=P.SEMILLA):
    """(nota del clip sin tapar (partes,), {'mapa', 'canal', 'segundo', 'zona', 'todo'}), de media con los rellenos dados.

    puntuar: función clips (n, canales, muestras) -> notas (n, partes del modelo), en puntos (logit).
    'mapa' sale con forma (canales, segundos, partes); el resto, (cuántos trozos, partes).
    Positivo = al taparlo la nota baja: ese trozo empujaba hacia "crisis". Negativo = empujaba hacia "calma".
    """
    n_canales, segundos = clip.shape[0], int(clip.shape[1] // fs)
    nota = np.asarray(puntuar(clip[None].astype(np.float32)))[0]
    # 1) El mapa: la mitad de las casillas tapadas al azar, muchas veces (los sorteos, repartidos entre los rellenos)
    sorteos = np.random.default_rng(semilla).random((P.N_SORTEOS, n_canales, segundos)) < 0.5
    grupos = np.array_split(sorteos, len(rellenos))
    bajadas = [nota[None] - np.asarray(puntuar(aplicar(clip, r, g, fs))) for r, g in zip(rellenos, grupos)]
    salida = {'mapa': _repartir(sorteos, np.concatenate(bajadas)).reshape(n_canales, segundos, -1)}
    # 2) Los trozos grandes, uno a uno
    m = plantillas(n_canales, segundos, zonas)
    todas, cortes = np.concatenate(list(m.values())), np.cumsum([len(x) for x in m.values()])[:-1]
    bajada = np.mean([nota[None] - np.asarray(puntuar(aplicar(clip, r, todas, fs))) for r in rellenos], axis=0)
    return nota, {**salida, **dict(zip(m, np.split(bajada, cortes)))}


def fiabilidad(puntuar, clip, relleno, mapa, fs, semilla=P.SEMILLA + 1):
    """(bajada al tapar lo más importante, bajada media al tapar lo mismo al azar). mapa: (canales, segundos).

    relleno: una calma que NO se haya usado para hacer el mapa; si no, el mapa se estaría examinando a sí mismo.
    """
    cuantas = int(round(P.PARTE_TAPADA * mapa.size))
    rng = np.random.default_rng(semilla)
    elegidas = [np.argsort(-mapa.ravel(), kind='stable')[:cuantas]] + [rng.choice(mapa.size, cuantas, replace=False) for _ in range(P.SORTEOS_AZAR)]
    mascaras = np.zeros((len(elegidas), mapa.size), bool)
    for i, e in enumerate(elegidas):
        mascaras[i, e] = True
    notas = np.asarray(puntuar(np.concatenate([clip[None].astype(np.float32), aplicar(clip, relleno, mascaras.reshape(-1, *mapa.shape), fs)]))).mean(axis=1)
    baja = notas[0] - notas[1:]
    return float(baja[0]), float(baja[1:].mean())
