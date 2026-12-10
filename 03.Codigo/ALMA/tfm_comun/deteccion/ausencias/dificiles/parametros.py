"""
Parámetros de las ausencias difíciles (F03.20.TUSZ).

Motivo para cambiar: que cambien las variantes que se prueban o sus ajustes.
"""

CARPETA = '20_ausencias_dificiles'

# El paciente de 🟢 eval cuyas ausencias no se detectaron (F03.19.TUSZ). Aquí entra como un paciente más del
# "dejar fuera uno": su pliegue es el siguiente a los 12 de F03.14.TUSZ.
PACIENTE_EVAL = 'aaaaafcf'

# Las variantes: sin nada (como F03.15-F03.19.TUSZ), cada paciente frente a sí mismo, con ausencias debilitadas, y las dos.
VARIANTES = ('base', 'paciente', 'debilitadas', 'paciente + debilitadas')
CON_CALIBRACION = {'base': False, 'paciente': True, 'debilitadas': False, 'paciente + debilitadas': True}
CON_DEBILITADAS = {'base': False, 'paciente': False, 'debilitadas': True, 'paciente + debilitadas': True}

# Cuánto queda del cambio respecto al fondo en cada copia debilitada (en log-amplitud): 0,5 = la mitad del cambio en
# log, es decir, la raíz de la subida (una subida de ×16 queda en ×4, como las de aaaaafcf); 0,3 la deja en ×2,3.
FACTORES_DEBILITAR = (0.5, 0.3)

# Para la nota por clip (AUROC): un clip de ausencia tiene al menos este tanto de ausencia; un clip de fondo está al
# menos a FONDO_LEJOS_S de cualquier crisis.
FRACCION_AUSENCIA_CLIP = 0.5
FONDO_LEJOS_S = 60
