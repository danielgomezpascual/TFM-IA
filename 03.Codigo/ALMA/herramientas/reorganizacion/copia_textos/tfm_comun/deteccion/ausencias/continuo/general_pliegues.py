"""
El detector general OFICIAL (mezcla DCRNN + XGBoost reentrenados con casi crisis, F03.10.TUSZ) en los pliegues de
F02.03.TUSZ: los casi crisis que puede usar cada pliegue y cuánto pesan.

Motivo para cambiar: que cambie cómo se adapta la receta de los casi crisis a un pliegue.

En sencillo: el detector oficial aprendió con 🔵 train (examen 'dev'). Pero 8 de los 12 pacientes con ausencias son de
🔵 train: ese modelo ya los vio. Para examinarlos sin trampa hace falta el mismo detector entrenado SIN ellos: el de
cada pliegue de F02.03.TUSZ (aprende con los otros 4 pliegues de 🔵 train + 🟡 dev).

    - Los casi crisis de los pacientes del propio pliegue no entran (eso ya lo hace deteccion/conjuntos.py: las filas
      nuevas llevan el pliegue de su paciente, y el pliegue k no entrena en el examen 'pliegue_k').
    - La receta de F03.10.TUSZ dice qué PARTE del peso se llevan los casi crisis (p. ej. el 10 %). En cada pliegue esa
      parte se calcula con SU entrenamiento: "los ejercicios trampa valen el 10 % del examen", sea cual sea el examen.
"""

import numpy as np

from tfm_comun.deteccion.casi_crisis.variantes import huella_variante


def pliegue_general(reparto, pacientes):
    """{paciente: pliegue de F02.03.TUSZ} de los pacientes dados (del reparto de F02.06.TUSZ)."""
    p = reparto[reparto.patient.isin(pacientes)].drop_duplicates('patient').set_index('patient').pliegue
    assert p.notna().all(), f'Pacientes sin pliegue (¿de 🟢 eval?): {sorted(p[p.isna()].index)}'
    return p.astype(int).to_dict()


def casi_fuera_del_pliegue(casi, reparto, k):
    """Máscara de los casi crisis que puede usar el pliegue k: los de pacientes que NO están en el pliegue k."""
    pliegue = reparto.drop_duplicates('patient').set_index('patient').pliegue
    return casi.patient.map(pliegue).ne(k).to_numpy()


def peso_normal_pliegue(reparto, k):
    """Lo que pesa, sumado, el entrenamiento de siempre (sin casi crisis) del examen 'pliegue_k'."""
    e = reparto[reparto.entrenar & (reparto.peso_entreno > 0) & reparto.split.isin(['train', 'dev'])
                & reparto.pliegue.ne(k)]
    if 'casi_crisis' in e:
        e = e[~e.casi_crisis.astype(bool)]
    return float(e.peso_entreno.sum())


def peso_casi_pliegue(reparto, n_casi, receta, k):
    """El peso de CADA casi crisis en el pliegue k (la misma cuenta que casi_crisis/variantes.peso_variante)."""
    if 'peso_clip' in receta:
        return float(receta['peso_clip'])
    f = float(receta['fraccion'])
    assert 0 < f < 1 and n_casi > 0, f'fraccion = {f}, casi crisis = {n_casi}'
    return round(f / (1 - f) * peso_normal_pliegue(reparto, k) / n_casi, 6)


def huella_pliegue(base_huella, casi_variante, peso):
    """Lo que identifica a las redes del pliegue (si cambia algo, se vuelven a entrenar)."""
    return {**base_huella, **huella_variante(casi_variante, peso)}


def parte_real(reparto_ampliado, k):
    """Qué parte del peso de entrenamiento del pliegue k se llevan los casi crisis (0-1): debe salir la de la receta."""
    e = reparto_ampliado[reparto_ampliado.entrenar & (reparto_ampliado.peso_entreno > 0)
                         & reparto_ampliado.split.isin(['train', 'dev']) & reparto_ampliado.pliegue.ne(k)]
    total = float(e.peso_entreno.sum())
    return float(e.loc[e.casi_crisis.astype(bool), 'peso_entreno'].sum()) / total if total else np.nan
