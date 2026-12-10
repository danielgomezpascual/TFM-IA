"""Qué clips no se usan nunca (ni para entrenar ni para examinar) y por qué.

Motivo para cambiar: que cambie qué se considera un clip inservible.

En sencillo: un clip "plano" es un trozo en el que el equipo estaba desconectado o apagado (ningún canal pasa de
10 µV, F02.05). No es EEG. Si además solo aparece en una clase (en 🏥 TUSZ, solo en 💤), la red podría aprender
"si está plano, no hay crisis": un atajo gratis. Por eso se quita en las dos partes (entrenar y examinar).
"""

MOTIVO_PLANO = 'plano (equipo desconectado)'


SIN_MOTIVO = '—'          # el clip se usa con normalidad (un guion, y no vacío, para que el CSV se lea siempre como texto)


def marcar_planos(tabla):
    """Copia de la tabla con dos columnas nuevas: usar (False en los clips planos) y motivo (por qué no se usa).

    Parámetros:
        tabla: reparto o control de F02.05, con la columna booleana 'plano'.
    Devuelve:
        DataFrame con 'usar' y 'motivo' (SIN_MOTIVO, '—', si el clip se usa).
    """
    tabla = tabla.copy()
    plano = tabla['plano'].astype(bool)
    tabla['usar'] = ~plano
    tabla['motivo'] = SIN_MOTIVO
    tabla.loc[plano, 'motivo'] = MOTIVO_PLANO
    return tabla
