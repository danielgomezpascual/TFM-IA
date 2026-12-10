"""
El examen en continuo de la rama de las ausencias (F03.16.TUSZ): los ficheros ENTEROS de los pacientes con ausencias,
recorridos por el detector de ausencias y por el detector general, con su regla de alarma.

Motivo para cambiar: que cambie cómo se organiza el examen en continuo de las ausencias (cada parte en su módulo).

Por qué hace falta: en F03.15.TUSZ los dos detectores se compararon con clips sueltos, y eso favorece al general (sus
clips de ausencia van alineados con la crisis y su 💤 está lejos de ellas). En continuo no hay clips elegidos: se
recorre todo, como en un hospital, y se cuenta lo que importa: cuántas ausencias se avisan y cuántas falsas alarmas.

    parametros.py      -> rejillas de reglas de alarma, límites de falsas alarmas y dónde se guarda todo.
    clips_rama.py      -> la señal entera de F03.14.TUSZ cortada en clips de 4 s cada 2 s, con sus 160 medidas.
    rama_pliegues.py   -> los 12 modelos de la rama (uno por paciente con ausencias), como en F03.15.TUSZ.
    general_pliegues.py-> el detector general OFICIAL por pliegues: los casi crisis y su peso en cada pliegue.
    alarmas_rama.py    -> la regla de alarma con clips que se solapan, y juntar alarmas de dos detectores.
    cuentas.py         -> de unas alarmas a las cuentas de cada paciente: ausencias avisadas y falsas alarmas.
    eleccion.py        -> probar todas las reglas, elegir la de cada paciente con los OTROS 11 y comparar.
"""
