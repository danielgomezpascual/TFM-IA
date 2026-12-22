"""
Detector por paciente en 🏥 TUSZ (F04.11.TUSZ): el detector general "vive" con cada paciente, aprende de sus sesiones
pasadas y se examina en las siguientes, como pasaría en la app.

Motivo para cambiar: que cambie cómo se adapta el detector a cada paciente o cómo se examina.

Imagen pendiente: fase_04_deteccion/tusz/img/detector_por_paciente.png

En sencillo (como el reconocimiento de voz del móvil, que al principio entiende a todos y con el uso aprende tu voz):
    1. Al principio, el paciente usa el detector GENERAL (el de F04.10.TUSZ + la cadena de F04.08.TUSZ).
    2. Cada vez que tiene una crisis confirmada, su detector se AFINA con lo que ya ha vivido: sus crisis y su EEG
       normal (sobre todo el que daba falsas alarmas).
    3. El examen es siempre HACIA DELANTE: cada sesión se examina con lo aprendido en las sesiones de ANTES.

    notas en continuo de 🟡 dev (F04.10.TUSZ) + redes y XGBoost generales
        ──► sesiones.py: qué pacientes sirven, en qué orden van sus sesiones y qué aprende cada una (los "planes")
        ──► aprender.py: los clips con los que se afina (sus crisis y su EEG normal) y cuánto pesa cada uno
        ──► recortes.py: más ejemplos de sus crisis, cortando los clips desplazados unos segundos (aumento de datos)
        ──► tapado.py: tapar canales al azar al afinar (aumento de datos)
        ──► modelos.py: afinar la DCRNN y el XGBoost generales con esos clips y poner nota
        ──► notas.py: las notas de todos los clips para una receta (con caché en disco, para poder parar y seguir)
        ──► examen.py: alarmas (con o sin la memoria de la retroalimentación) contadas SOLO en las sesiones de examen
        ──► seguro.py: regla de seguridad (p7): el detector propio solo donde se lo ha ganado en sesiones pasadas

Módulos (uno por responsabilidad):
    parametros.py -> todo lo que se fija ANTES de mirar: pacientes, afinado, aumentos y la escalera de recetas.
    sesiones.py   -> pacientes que sirven, orden de sesiones y planes de examen ('pasado' y 'dejar_fuera').
    aprender.py   -> los clips de aprendizaje de un plan y sus pesos.
    recortes.py   -> recortes desplazados de las crisis.
    tapado.py     -> ClipsEnMemoria que tapa canales al azar al entrenar.
    modelos.py    -> afinar la DCRNN y el XGBoost y puntuar.
    notas.py      -> las notas de una receta para todos los clips, con caché.
    examen.py     -> el generador de alarmas de una receta y el recuento por crisis aprendidas.
    seguro.py     -> la regla de seguridad (p7): propio o general en cada sesión, según sus sesiones pasadas.
"""
