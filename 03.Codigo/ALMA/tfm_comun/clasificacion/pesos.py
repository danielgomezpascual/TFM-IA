"""Peso de cada clase al entrenar.

Motivo para cambiar: que cambie cómo se compensan las clases grandes y pequeñas.

Con pesos "inversos a la frecuencia" cada clase pesa lo mismo en total: si CF tiene 1.500 crisis y CT 50,
cada crisis de CT pesa 30 veces más que una de CF. Así la red no aprende a decir siempre "CF".
    peso de una crisis de la clase c = total de crisis / (número de clases × crisis de la clase c)
Se calcula con 🔵 train + 🟡 dev. En la validación cruzada cada pliegue puede recalcularlo con sus crisis
de entrenamiento (cambia muy poco).
"""


def pesos_por_clase(crisis, columna='clase_tang'):
    """Diccionario clase -> peso de cada crisis de esa clase (con las crisis que tienen pliegue: train + dev)."""
    n = crisis[crisis.pliegue.notna()][columna].value_counts()
    return {clase: float(n.sum() / (len(n) * cuenta)) for clase, cuenta in n.items()}
