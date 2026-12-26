"""Parámetros de la calma de los pacientes sin crisis (F04.17.TUSZ).

Motivo para cambiar: que cambie cuánta calma entra en el entrenamiento o cuánto pesa.

Por qué no es lo mismo que las casi crisis (F04.09-F04.10.TUSZ, descartadas): aquellas se elegían por tener la nota MÁS
ALTA (las más parecidas a una crisis), eran 1.290 de 84 pacientes y cada una pesaba 5,3 veces un clip normal. Aquí la
calma se coge AL AZAR, de muchos más pacientes, y cada clip pesa poco.
"""

CLIPS_POR_PACIENTE = 120        # como mucho 120 clips de 12 s (24 min) de cada paciente
SEPARACION_S = 12               # sin solape entre ellos
SEMILLA = 42
# Qué parte del peso total del entrenamiento se lleva esta calma. Todos los pacientes sin crisis pesan lo mismo.
CANDIDATOS = {'calma_10': 0.10, 'calma_25': 0.25}
# Fuera: los clips que tocan una descarga dudosa (posible punta-onda sin anotar) y los planos. Los artefactos se quedan:
# el detector tiene que aprender que un artefacto no es una crisis.
PICO_MIN_UV = 5
