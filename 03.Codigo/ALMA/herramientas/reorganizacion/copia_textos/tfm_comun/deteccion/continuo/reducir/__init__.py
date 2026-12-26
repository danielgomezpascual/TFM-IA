"""
Reducir las falsas alarmas del examen en continuo de 🏥 TUSZ (F03.08.TUSZ), SIN reentrenar ningún modelo.

Motivo para cambiar: que cambie cómo se organiza la reducción de falsas alarmas (cada parte está en su módulo).

    parametros.py        -> los cuatro cambios que se prueban (uno por peldaño), sus opciones y cómo se decide.
    notas.py             -> cambios en la nota clip a clip: suavizarla, quitar clips con artefacto, umbral por sesión.
    retroalimentacion.py -> alarmas cuyo umbral sube cada vez que una alarma resulta falsa (como si el cuidador la marcara).
    rejilla_pacientes.py -> probar todas las reglas guardando las cuentas de cada paciente, elegir y la cifra por pliegues.
    cadena.py            -> aplicar de golpe los cambios que se quedaron (para juzgar otros modelos igual, F03.10.TUSZ).
    diagnostico.py       -> mirar de dónde salen las falsas alarmas (amplitud y espectro de sus clips).

Todo es CAUSAL: la nota de un clip solo usa ese clip y los anteriores, como pasaría en un hospital en tiempo real.
"""
