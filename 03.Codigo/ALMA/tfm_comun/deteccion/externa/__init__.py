"""Un detector EXTERNO, ya entrenado por otros: SeizureTransformer (F04.20.TUSZ, 2026-12-17).

    parametros.py -> de dónde sale, cómo se le da el EEG y cuándo merece la pena seguir (fijado ANTES de mirar).
    red.py        -> la red, con los mismos nombres que sus pesos (model.pth).
    entrada.py    -> del EDF a lo que la red espera: 19 electrodos, 256 Hz, escala y filtros.
    notas.py      -> la nota de cada clip de 12 s, de dos formas: como sus autores y mirando solo hacia atrás.
"""
