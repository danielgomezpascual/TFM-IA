"""
Detección general de crisis en 🏥 TUSZ (F03.02.TUSZ y siguientes): un modelo para todos los pacientes que dice, de
cada clip de 12 s, si es ⚡ ictal o 💤 interictal, y cómo se mide si lo hace bien.

Motivo para cambiar: que cambie cómo se entrena o se mide la detección general.

    reparto_final_tusz.csv (F02.06.TUSZ) + medidas de cada clip (linea_base/)
        ──► conjuntos.py: qué filas entrenan y cuáles se examinan (🔵 train → 🟡 dev, 🔵+🟡 → 🟢 eval, pliegues)
        ──► recorte.py: las medidas del 💤 que entrena, con su recorte (F02.06: dura lo que un ⚡ del paciente)
        ──► modelo_general.py: elegir ajustes con 🟡 dev, entrenar y poner nota a cada clip
        ──► metricas.py: AUC (con intervalo), sensibilidad por clip y por crisis, falsas alarmas por hora
        ──► por_grupos.py: las mismas cifras por tipo de crisis, por paciente y en los controles de F02.04.TUSZ

Las medidas de cada clip (160 números) son las de linea_base/ (las mismas que en 🧒 CHB-MIT), para que las dos
líneas base se puedan comparar. Lo usarán también las redes de 🏥 TUSZ: cambian las notas, no la forma de medirlas.

Módulos (uno por responsabilidad):
    parametros.py     -> umbral de detección, rejilla de XGBoost, repeticiones del intervalo (fijados ANTES de mirar).
    conjuntos.py      -> las filas de cada examen y de su entrenamiento.
    recorte.py        -> medidas con el recorte de entrenamiento de F02.06.
    modelo_general.py -> entrenar un XGBoost general y puntuar; elegir ajustes con 🟡 dev.
    metricas.py       -> las cifras de un examen.
    por_grupos.py     -> las cifras por tipo de crisis, por paciente y en los controles.
    comparacion.py    -> comparar dos modelos por parejas y mezclarlos.
    continuo/         -> el examen en continuo: ficheros enteros, alarmas, crisis detectadas y falsas alarmas por 24 h
                         (F03.06.TUSZ y F03.07.TUSZ), y cómo reducir las falsas alarmas (F03.08.TUSZ).
    casi_crisis/      -> los "casi crisis" de 🔵 train (EEG que se confunde con una crisis) y el reentreno con ellos
                         (F03.09.TUSZ y F03.10.TUSZ).
    por_paciente/     -> el detector por paciente: el general afinado con las sesiones pasadas de cada paciente y
                         examinado hacia delante (F03.11.TUSZ).
    examen_final/     -> el examen final en 🟢 eval, una sola vez: los papeles de cada detector fijados antes de abrirlo
                         (oficial: el general; extra: el por paciente) y cómo se recuperan los modelos (F03.12.TUSZ).
    ausencias/        -> la rama de las ausencias (🟩 absz (🔹)): clips cortos de 4 s, margen corto, otras crisis como
                         negativos y un pliegue por paciente con ausencias (F03.14.TUSZ y siguientes).
"""
