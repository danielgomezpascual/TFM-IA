"""Cuándo se acepta una mejora de la clasificación y cuándo se para (Fase 5, 🏥 TUSZ).

Motivo para cambiar: que cambie la regla para quedarse con un modelo nuevo.

Fijada el 2026-12-18, ANTES de probar ninguna mejora, con la revisión de dos agentes (neurólogo y estadístico).
Hay que declararlo en la memoria: el criterio (antes, la F1 macro) se cambió DESPUÉS de ver los resultados de
F05.01-F05.09.TUSZ, y 🟢 eval ya se había abierto una vez.

Se comparan por parejas el modelo nuevo y el de partida, con las mismas crisis y los mismos pliegues. Vale si:
    a) la media de la F1 de CF y la de GN (con las CT dentro de GN) sube al menos MEJORA_MINIMA
    b) el intervalo de esa diferencia, sorteando pacientes, queda entero por encima de 0
    c) no se pierden más de MAX_AUSENCIAS_PERDIDAS ausencias (aciertos que se pierden menos los que se ganan)
    d) con los clips desplazados (F05.08.TUSZ) no empeora con claridad (el intervalo no queda entero por debajo de 0)
Parada: MAX_PRUEBAS pruebas (medidas de ritmo y crisis entera), una variante de cada una. Si fallan las dos, se queda el
modelo vigente y no se reentrena la red. La F1 macro se sigue dando siempre, pero no decide.
"""

CLASES_QUE_DECIDEN = ('CF', 'GN')
MEJORA_MINIMA = 0.02
NIVEL_INTERVALO = 0.975            # más exigente que el 95 % porque se hacen dos pruebas
MAX_AUSENCIAS_PERDIDAS = 3
MAX_PRUEBAS = 2
