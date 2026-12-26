"""
El freno: si falta algo por medir, el notebook se para antes de entrenar nada.

Motivo para cambiar: que cambie qué fallos de lectura impiden seguir.

En sencillo: con clips sin medir, las recetas y A0 ya no se examinan con los mismos datos, y la conclusión no vale.
Es mejor parar aquí que dar un resultado que parece bueno. (La primera ejecución de F03.00.CHB siguió adelante con 2.199
clips sin medir.)
"""

import numpy as np


def comprobar_medidas(medidas, errores, adaptador):
    """Para el notebook si algún trozo de EDF ha fallado o si algún clip que A0 sí mide se ha quedado vacío.

    Parámetros:
        medidas: {receta: array (clips, medidas)}, con la del adaptador incluida.
        errores: tabla de calcular_recetas() (file, error). adaptador: el nombre de la receta A0.
    """
    assert errores.empty, (f'{len(errores)} trozos de EDF no se han podido leer. El primero: {errores.file.iloc[0]} · '
                           f'{errores.error.iloc[0]}. Al volver a ejecutar, solo se repiten las partes con fallos.')
    con_senal = ~np.isnan(medidas[adaptador]).all(axis=1)
    for receta, m in medidas.items():
        vacios = int((np.isnan(m).all(axis=1) & con_senal).sum())
        assert vacios == 0, f'La receta {receta} ha dejado sin medir {vacios} clips que A0 sí mide.'
