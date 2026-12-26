"""
Parámetros de "cada paciente, su alarma" (F04.14.TUSZ): todo se fija AQUÍ, antes de ejecutar el notebook.

Motivo para cambiar: que cambie qué se prueba con las dos marcas del cuidador o cómo se decide si funcionan.

Decidido por Dani el 2026-12-16, DESPUÉS de ver 🟢 eval (tres aperturas) y de una prueba rápida en 🟡 dev y en los
pliegues, sin el vigilante de ausencias, en la que las dos marcas mejoraban. Se declara en la memoria.
"""

# ---- Las dos marcas ----
# El listón de A es un umbral relativo u ("la nota está en el (1 - u) más alto"). Cada marca mueve esa parte de arriba:
#   "era falsa"                 -> se estrecha: (1 - u) x (1 - SUBE)    (el listón SUBE: suena menos)
#   "hubo crisis y no sonó"     -> se ensancha: (1 - u) / (1 - BAJA)    (el listón BAJA: suena más)
# Con SUBE = BAJA, una marca de cada se anulan.
PASOS_SUBE = (0.2, 0.4, 0.6)
PASOS_BAJA = (0.0, 0.2, 0.4)            # 0 = solo existe la marca "era falsa" (lo de F04.08.TUSZ)
TOPE_LISTON = 0.99999                   # lo más alto que puede llegar (el 0,001 % más alto)
SUELO_LISTON = 0.70                     # lo más bajo (el 30 % más alto)

# ---- La rejilla del listón de salida (el mismo para todos el primer día; luego, cada paciente el suyo) ----
UMBRALES_SALIDA = (0.85, 0.90, 0.95, 0.97, 0.98, 0.99, 0.993, 0.995)
EVIDENCIAS_S = (0, 2, 4, 8)             # segundos de más por encima del listón para que suene
# El vigilante B (la firma de punta-onda) y la fusión no se tocan: los de F04.11.TUSZ.

# ---- Cómo se elige la regla: por turnos en los pliegues (2.ª versión, decidido por Dani el 2026-12-16) ----
# La 1.ª versión la elegía en 🟡 dev (37 pacientes con crisis) y en los pliegues se pasó: 14,2 falsas / 24 h. Ahora se elige
# con 4 pliegues y se examina en el 5.º, por turnos (206 pacientes con crisis). Decidido DESPUÉS de ver la 1.ª versión.
# 11 en vez de 12 para dejar margen: en los pacientes que no han elegido suele dar alguna más.
LIMITE_ELEGIR = 11

# ---- El cuidador: con qué probabilidad marca cada cosa ----
# (falsas alarmas, crisis sin aviso que no son ausencias, ausencias sin aviso). Las ausencias duran segundos y son
# fáciles de no ver: por eso van aparte. Son supuestos, no medidas.
CUIDADORES = {
    'perfecto': (1.0, 1.0, 1.0),
    'atento': (0.8, 0.6, 0.3),
    'despistado': (0.5, 0.3, 0.1),
}
SEMILLAS_CUIDADOR = (0, 1, 2, 3, 4)     # los que se olvidan se repiten 5 veces (qué se olvida es azar)

# ---- La decisión (cada pliegue, con la regla que eligieron los otros 4; igual que en la 1.ª versión) ----
MAX_FALSAS = 12                         # a) como mucho 12 falsas / 24 h
GANANCIA_MINIMA = 0.05                  # b) al menos 5 puntos más de sensibilidad equilibrada que sin marcas
PERDIDA_AUSENCIAS = 2                   # c) como mucho 2 ausencias menos que sin marcas
MAX_TIEMPO_SONANDO = 0.03               # d) fuera de las crisis, sonando como mucho el 3 % del tiempo (que no haga trampa)
CUIDADOR_REALISTA = 'atento'            # e) con este cuidador sigue ganando a "sin marcas"


# =====================================================================================================================
# F04.15.TUSZ · medir bien las dos marcas (Dani, 2026-12-17; de la revisión del neurólogo y el científico de datos)
# Fijado ANTES de ejecutar F04.15, DESPUÉS de saber que el 67 % de F04.14 incluía alarmas que ya venían sonando.
# =====================================================================================================================
SEPARACION_EPISODIO_S = 60              # crisis a menos de 60 s = un episodio (la misma fusión que la alarma)
MARGEN_AVISO_S = 10                     # el aviso es propio si empieza, como pronto, 10 s antes del episodio
VECES_AZAR = 20
UMBRALES_SIN_MARCAS = (0.97, 0.98, 0.985, 0.99, 0.993, 0.995, 0.997, 0.998, 0.999)

# Cuidadores: (marca las falsas, ve las crisis, ve las ausencias, se confunde). "Se confunde": si suena bien pero no ve
# la crisis, la trata como una falsa más. Son supuestos, no medidas.
CUIDADORES_BIEN = {
    'perfecto': (1.0, 1.0, 1.0, 0.0),
    'atento, se confunde': (0.8, 0.6, 0.3, 1.0),
    've poco, se confunde': (0.8, 0.2, 0.1, 1.0),
    'atento + repaso': (1.0, 0.6, 0.3, 0.0),
    've poco + repaso': (1.0, 0.2, 0.1, 0.0),
    'quien repasa lo marca todo': (1.0, 1.0, 1.0, 0.0),
}
# Tres formas de usar la app (la tercera, añadida por Dani el 2026-12-17 DESPUÉS de ver las dos primeras). La regla de cada una se elige con SU cuidador (no con el perfecto, que no existe):
#   'en casa'      nadie revisa el EEG: marcar "era falsa" mueve el listón aunque el cuidador se equivoque.
#   'con repaso'   "no vi nada" NO mueve el listón: solo lo sube una falsa confirmada por quien repasa el EEG guardado.
#   'repaso completo'  quien repasa mira TODO el EEG guardado, no solo las alarmas: marca también las crisis sin aviso.
USOS = {'en casa': 'atento, se confunde', 'con repaso': 've poco + repaso', 'repaso completo': 'quien repasa lo marca todo'}
# Un uso vale si, por turnos y frente a "sin marcas" (también por turnos): a) <= 12 falsas / 24 h; b) al menos 5 puntos
# más de equilibrada (episodios con aviso propio); c) como mucho 2 ausencias menos; d) la media por paciente mejora (el
# intervalo entero por encima de 0). Se usan GANANCIA_MINIMA, PERDIDA_AUSENCIAS y MAX_FALSAS de arriba.

# =====================================================================================================================
# F04.16.TUSZ · no olvidar lo normal del paciente al cambiar de fichero (Dani, 2026-12-17). Fijado ANTES de ejecutarlo.
# =====================================================================================================================
# Se queda si, por turnos, en "sin marcas" o en "con repaso" la equilibrada sube al menos MEJORA_SESION, en ninguna de las
# dos baja más de PERDIDA_SESION, se avisan como mucho 2 ausencias menos y hay <= 12 falsas / 24 h en las dos.
MEJORA_SESION = 0.01
PERDIDA_SESION = 0.01


# =====================================================================================================================
# F04.17.TUSZ · aprender también de los pacientes sin crisis (mejora 3; Dani, 2026-12-17). Fijado ANTES de ejecutarlo.
# =====================================================================================================================
# Un candidato vale si, por turnos y frente a las notas de antes, en "sin marcas" y "con repaso": a) en alguna la
# equilibrada sube al menos MEJORA_CALMA; b) en ninguna baja más de PERDIDA_CALMA; c) como mucho 2 ausencias menos en las
# dos; d) <= 12 falsas / 24 h en las dos; e) en ninguna empeora claramente la media por paciente (intervalo entero < 0).
# Si valen los dos candidatos, gana el de mayor equilibrada media de las dos situaciones.
MEJORA_CALMA = 0.02
PERDIDA_CALMA = 0.01
