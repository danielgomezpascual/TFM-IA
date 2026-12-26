"""
Parámetros del examen final de 🏥 TUSZ (F03.12.TUSZ): todo se fija AQUÍ, antes de abrir 🟢 eval.

Motivo para cambiar: que cambien los papeles de los detectores o lo que se mide en el examen final.

⚠️ Una vez abierto 🟢 eval (EXAMEN_FINAL = True en el notebook), cambiar algo de aquí convierte el examen final en un
examen más de prueba: papeles.py lo detecta y para.
"""

CARPETA = '12_examen_final'

# Partición del examen final y carpeta donde se guardan sus clips en continuo (la de F03.06.TUSZ: clips/eval/, al lado de
# clips/dev/, sin pisar nada de 🟡 dev).
PARTICION = 'eval'
CARPETA_CLIPS_CONTINUO = '06_continuo'

# ---- Los papeles (decididos el 2026-12-06, antes de abrir 🟢 eval) ----
#   oficial -> el detector GENERAL: mezcla DCRNN + XGBoost reentrenados con casi crisis (F03.10.TUSZ) y la cadena de
#              alarmas de F03.08.TUSZ (artefactos + retroalimentación). Es la nota del TFM, salga lo que salga.
#   extra   -> el detector POR PACIENTE (F03.11.TUSZ, receta p3: red y XGBoost afinados con sus sesiones pasadas),
#              añadido después de mirar 🟡 dev. Solo en los pacientes de 🟢 eval con sesiones de examen. No sustituye a
#              la oficial aunque salga mejor.
#   referencias -> los modelos de la escalera con su regla de F03.07.TUSZ (sin cadena): para ver qué aporta cada paso.
PAPEL_OFICIAL = 'general'
PAPEL_EXTRA = 'por_paciente'
MODELOS_CLIPS = ('XGBoost', 'GRU', 'DCRNN', 'mezcla DCRNN + XGBoost',
                 'XGBoost + casi', 'DCRNN + casi', 'mezcla + casi (oficial)')
MODELO_OFICIAL_CLIPS = 'mezcla + casi (oficial)'
REFERENCIAS_CONTINUO = ('XGBoost', 'GRU', 'DCRNN', 'mezcla DCRNN + XGBoost')

# El examen extra "dejar fuera una sesión" (F03.11.TUSZ §8) no se repite en 🟢 eval: era optimista (usa el futuro) y
# solo se miró como complemento. La cifra del detector por paciente es la de examen hacia delante.
HACER_DEJAR_FUERA = False
