"""
Qué casi crisis usa cada variante del reentreno y cuánto pesa cada uno (F03.10.TUSZ).

Motivo para cambiar: que cambie cómo se convierte una receta de parametros.VARIANTES_CASI en filas y pesos.

En sencillo, dos formas de decir cuánto pesan:
    - Ronda 1, 'peso_clip': cada casi crisis pesa lo mismo que un clip normal (o el triple). Si hay muchos casi crisis,
      entre todos se llevan casi todo el entrenamiento (fue lo que pasó: el 53 % y el 77 %).
    - Ronda 2, 'fraccion': se decide cuánto se llevan ENTRE TODOS (p. ej. el 10 %) y se reparte entre ellos.
      Ejemplo cotidiano: no es "cada ejercicio trampa vale 1 punto", sino "los ejercicios trampa valen el 10 % del examen".

La cuenta de la fracción: si el resto del entrenamiento pesa S y queremos que los casi crisis sean la parte f del total,
entre todos tienen que pesar f / (1 - f) · S, y cada uno, eso dividido por cuántos hay.
Se calcula con 🔵 train (el examen 'dev'); en el examen 'eval' (🔵 train + 🟡 dev) la parte real sale algo menor.
"""

import numpy as np

from tfm_comun.deteccion.casi_crisis.almacen import huella_casi


def pacientes_con_crisis(reparto, split=('train',)):
    """Pacientes con al menos un clip ⚡ ictal en esas particiones del reparto."""
    return set(reparto.loc[reparto.split.isin(split) & reparto.clase.eq('ictal'), 'patient'])


def mascara_variante(casi, reparto, receta):
    """Máscara (array de True/False, en el orden de `casi`) de los casi crisis que usa la receta."""
    m = np.ones(len(casi), dtype=bool)
    if receta.get('distancia_min_s'):
        m &= casi.distancia_s.to_numpy(float) > receta['distancia_min_s']     # inf (fichero sin crisis) también vale
    if receta.get('solo_sin_crisis'):
        m &= ~casi.patient.isin(pacientes_con_crisis(reparto)).to_numpy()
    assert m.any(), f'La receta {receta} no deja ningún casi crisis.'
    return m


def peso_normal(reparto, split=('train',)):
    """Lo que pesa, sumado, el entrenamiento de siempre (sin casi crisis) en esas particiones."""
    e = reparto[reparto.entrenar & (reparto.peso_entreno > 0) & reparto.split.isin(split)]
    if 'casi_crisis' in e:
        e = e[~e.casi_crisis.astype(bool)]
    return float(e.peso_entreno.sum())


def peso_variante(reparto, n_casi, receta):
    """El peso de CADA casi crisis de la receta (redondeado, para que la huella de las redes sea estable)."""
    if 'peso_clip' in receta:
        return float(receta['peso_clip'])
    f = float(receta['fraccion'])
    assert 0 < f < 1, f'fraccion = {f}: tiene que estar entre 0 y 1.'
    return round(f / (1 - f) * peso_normal(reparto) / n_casi, 6)


def huella_variante(casi_variante, peso):
    """Lo que identifica a las redes de una variante: qué casi crisis y cuánto pesan.

    Con todos los casi crisis y peso 1 o 3 da la misma huella que en la ronda 1: las redes ya entrenadas se leen.
    """
    return {'casi_crisis': huella_casi(casi_variante), 'peso_casi': peso}
