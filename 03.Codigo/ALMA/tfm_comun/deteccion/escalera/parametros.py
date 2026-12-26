"""Los peldaños de la escalera y las reglas para quedarse con uno, fijados ANTES de mirar (plan, 2026-12-11).

Motivo para cambiar: que cambie un peldaño o una regla. Si cambia después de ver resultados, se apunta como
"cambiado después de mirar".
"""

# Peldaños, en orden. Cada uno añade una cosa al anterior QUE SE HAYA QUEDADO.
ESCALONES = [
    {'nombre': 'E0 · base', 'fondo': False, 'debiles': False},
    {'nombre': 'E1 · + lo normal', 'fondo': True, 'debiles': False},
    {'nombre': 'E2 · + copias débiles', 'fondo': None, 'debiles': True},     # fondo None = lo que se haya quedado
]

# Regla 3 · Un peldaño se queda solo si MEJORA DE VERDAD en el tipo objetivo (las ausencias):
#   - su intervalo emparejado por pacientes (AUC del tipo frente a todo el 💤) queda del lado bueno (> 0), o
#   - mejoran al menos 8 de los 12 pacientes con ausencias (AUC de sus ausencias frente a todo el 💤).
TIPO_OBJETIVO = 'absz'
PACIENTES_MEJORAN = (8, 12)            # 8 de 12; con otro número de pacientes, la misma proporción redondeada arriba

# Regla 4 · No empeorar el resto: en cada tipo con al menos 3 pacientes, el límite inferior de la diferencia
# emparejada (nuevo − base) tiene que quedar por encima de −X. X = el mayor de 0,05 (5 puntos de AUC) y el doble
# de lo que varía la AUC de ese tipo entre 3 semillas del peldaño base. Los tipos con menos pacientes se describen.
X_MINIMO = 0.05
VECES_VARIACION = 2
SEMILLAS_VARIACION = (42, 43, 44)
MINIMO_PACIENTES_REGLA = 3
