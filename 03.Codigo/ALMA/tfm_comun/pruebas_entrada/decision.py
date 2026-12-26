"""
La decisión de cada prueba: ¿hay que rehacer la entrada de esta fase y con qué receta?

Motivo para cambiar: que cambie cómo se elige entre las recetas que ganan.

Regla (fijada antes de mirar, igual en las tres fases):
    1. Solo cuentan las recetas que pasan el listón de su fase (prediccion.py, deteccion.py, clasificacion.py).
    2. De ellas, la de más mejora. Si otra se queda a menos de EMPATE_RECETAS, se elige la que cambia menos cosas
       (ORDEN_SENCILLEZ: B y C cambian una cosa; D, dos), porque rehacer cuesta menos y se explica mejor.
    3. Si ninguna pasa el listón, la entrada de hoy (A) se queda: el adaptador no está quitando nada que se note.
"""

from tfm_comun.pruebas_entrada.parametros import EMPATE_RECETAS, ORDEN_SENCILLEZ


def elegir_receta(comparaciones, columna_mejora, empate=EMPATE_RECETAS):
    """La receta elegida (o None si ninguna gana). comparaciones: tabla con una fila por receta, 'gana' y columna_mejora."""
    ganan = comparaciones[comparaciones.gana.astype(bool)]
    if ganan.empty:
        return None
    mejor = ganan[columna_mejora].max()
    casi = [r for r in ORDEN_SENCILLEZ if r in ganan.index and ganan.loc[r, columna_mejora] >= mejor - empate]
    return casi[0]


def lectura_reproduce(valor_a, valor_a0, tolerancia):
    """True si la receta A (leída del EDF) da casi lo mismo que A0 (los clips del adaptador)."""
    return abs(valor_a - valor_a0) <= tolerancia
