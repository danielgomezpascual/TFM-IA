"""
El examen en continuo de 🏥 TUSZ (F04.06.TUSZ, F04.07.TUSZ y F04.08.TUSZ): ficheros ENTEROS, clip a clip, como en un hospital.

Motivo para cambiar: que cambie cómo se organiza el examen en continuo (cada parte está en su módulo).

    parametros.py -> cómo se corta el EEG entero, la rejilla de la regla de alarma y el criterio para elegirla.
    preparar.py   -> cada EDF entero pasa por la cadena de la Fase 2 (F02.02 + F02.05) y se etiqueta clip a clip.
    recorrer.py   -> (desde el 2026-12-15) cada EDF entero con un clip cada 2 s y lo normal del paciente, puntuado en
                     el mismo paso por todos los modelos que no vieron al paciente (pliegues y 🟡 dev).
    modelos.py    -> recuperar esos modelos (XGBoost E0/E1 por examen, DCRNN d4/d5) y comprobar que son los mismos.
    notas.py      -> poner nota a esos clips con los modelos ya elegidos (XGBoost, GRU, DCRNN), sin entrenar nada.
    alarmas.py    -> de las notas a alarmas, y cómo se miden: crisis detectadas, falsas alarmas por 24 h y retraso.
    fuente.py     -> de dónde salen las notas de 🟡 dev para F04.07 y F04.08 (F04.06.TUSZ, o F04.10.TUSZ si reentrena).
    reducir/      -> reducir las falsas alarmas sin reentrenar: suavizar, quitar artefactos, umbral por paciente y
                     retroalimentación, juzgados con la cifra por pliegues de pacientes (F04.08.TUSZ).
"""
