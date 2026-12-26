"""
Lo normal de cada paciente (F02.05.TUSZ): con qué se compara cada clip, sin mirar el futuro. Solo 🏥 TUSZ.

Motivo para cambiar: que cambie cómo se calcula o se usa "lo normal" de cada paciente.

En sencillo: una ausencia floja solo destaca frente al EEG normal de SU paciente (F00.01.TUSZ: las de aaaaafcf
suben ×7 sobre su fondo; las demás, ×39). La red no lo sabía: veía cada clip suelto. Aquí se calcula, para cada
segundo de cada fichero, la mediana de los 10 minutos ANTERIORES (lo que podría hacer una app en directo) y, para
cada clip, ese fondo en el momento en que empieza. La red recibe después dos entradas: el EEG tal cual y su
diferencia con lo normal (F02.07).

    EDF entero ──► limpio como F02.02 (16 canales) ──► log-FFT de cada segundo ──► mediana de los 10 min anteriores
        (cada 10 s) ──► fondos/<split>/<fichero>.npy ──► el fondo de cada clip ──► fondo_clips/<misma ruta que sus clips>

Módulos (uno por responsabilidad):
    parametros.py -> los minutos hacia atrás, cada cuánto se calcula, la historia mínima y las copias debilitadas.
    calculo.py    -> la log-FFT de un fichero entero y su fondo causal (sin mirar el futuro).
    clips.py      -> el fondo de cada clip, guardarlo junto a sus clips y leerlo (como carga.cargar_lfft).
    debiles.py    -> las copias debilitadas de las crisis (solo al entrenar): fondo + factor × (clip − fondo).
"""
