"""
La rama de las ausencias en 🏥 TUSZ (F03.14.TUSZ y siguientes): un detector solo para las 🟩 absz (🔹).

Motivo para cambiar: que cambie cómo se organiza la rama de las ausencias (cada parte está en su módulo).

Por qué una rama aparte: en 🟢 eval (F03.12.TUSZ) el detector general apenas ve las ausencias. Son crisis muy cortas
(unos segundos) y llegan en rachas: con clips de 12 s y 5 min de margen se pierden. Esta rama NO toca nada de lo
anterior (la Fase 3 general está cerrada): parte de los EDF y de las tablas de la Fase 1 y prepara sus propios datos.

    F03.14.TUSZ (datos)  ──► clips cortos de 4 s, margen corto, otras crisis como negativos, pliegues por paciente
    F03.15.TUSZ          ──► línea base (medidas + XGBoost)
    F03.16.TUSZ          ──► examen en continuo y comparación con el detector general sobre las mismas ausencias
    F03.17.TUSZ          ──► red (solo si el examen en continuo dice que merece la pena)

Módulos (uno por responsabilidad):
    parametros.py -> duración y salto de los clips, márgenes, qué es "ausencia", cuánta señal de los otros pacientes.
    margenes.py   -> cuánto 💤 interictal le queda a cada paciente con cada margen (antes de leer ninguna señal).
    rejilla.py    -> dónde empieza cada clip y de qué clase es (ausencia, otra crisis, 💤 interictal o excluido).
    senal.py      -> leer un EDF entero y dejarlo limpio como F02.02 (16 canales comunes, 256 Hz).
    clips.py      -> de la señal limpia a la log-FFT de cada segundo de cada clip (como F02.05, sin normalizar).
    dudosos.py    -> posible punta-onda SIN ANOTAR en el 💤: regla sobre la señal (nunca el modelo); esos 💤 no se usan.
    pliegues.py   -> un pliegue por paciente con ausencias (se deja fuera uno cada vez).
    auditoria.py  -> si algún dato de la grabación (montaje, equipo, canales) delata la ausencia sin mirar el EEG.
    medidas.py    -> las 160 medidas de cada clip (las de linea_base/), fichero a fichero (F03.15.TUSZ).
    pesos.py      -> los pesos para aprender: por grupos (ausencia, 💤 propio, otras crisis, 💤 de los demás) y por paciente.
    evaluacion.py -> las cifras: AUROC frente a cada tipo de negativo, control del montaje, ausencias detectadas.
    general.py    -> las notas del detector general sobre las mismas ausencias (F03.02 + F03.05), para comparar.
    continuo/     -> el examen en continuo de F03.16.TUSZ (ficheros enteros, regla de alarma, los dos detectores).
"""
