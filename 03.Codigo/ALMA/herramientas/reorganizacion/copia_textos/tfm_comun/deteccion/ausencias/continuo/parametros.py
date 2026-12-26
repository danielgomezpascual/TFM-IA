"""
Parámetros del examen en continuo de las ausencias (F03.16.TUSZ): todo se fija AQUÍ, antes de mirar.

Motivo para cambiar: que cambien las reglas que se prueban, los límites de falsas alarmas o cómo se cuentan.

En sencillo:
    - Los DOS detectores recorren los MISMOS ficheros enteros de los pacientes con ausencias de 🔵 train + 🟡 dev.
    - Cada paciente recibe sus notas de modelos que NO le han visto (los pliegues de cada detector).
    - Cada detector prueba muchas reglas de alarma (umbral, clips seguidos, fusión). La regla de CADA paciente se elige
      con los otros 11 y se cuenta en él: nadie se examina con la regla que eligió para sí mismo.
    - 🟢 eval (el paciente aaaaafcf) no se toca: queda para el examen final de la rama.
"""

from tfm_comun.deteccion.casi_crisis.parametros import REJILLA_UMBRAL_REENTRENO
from tfm_comun.deteccion.continuo.parametros import MAX_FALSAS_24H, REJILLA_FUSION_S, REJILLA_SEGUIDOS
from tfm_comun.deteccion.continuo.reducir.parametros import LIMITES_FALSAS_24H as _LIMITES

CARPETA = '16_ausencias_continuo'
PARTICIONES = ('train', 'dev')          # 🟢 eval, cerrado

# ---- Reglas de alarma que se prueban ----
# Detector de ausencias: clips de 4 s que empiezan cada 2 s. "seguidos" = clips seguidos por encima del umbral:
#   1 -> 4 s de evidencia · 2 -> 6 s · 3 -> 8 s · 4 -> 10 s. Una ausencia dura unos 6 s (mediana): más no tiene sentido.
# Sus notas son bajas (en F03.15.TUSZ, el 99 % del 💤 propio queda por debajo de 0,16): la rejilla baja mucho.
REJILLA_UMBRAL_RAMA = (0.01, 0.02, 0.03, 0.05, 0.07, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80,
                       0.90, 0.95, 0.98)
REJILLA_SEGUIDOS_RAMA = (1, 2, 3, 4)
# En TODO 🟡 dev (F03.18.TUSZ) la pareja elegida quedó en el umbral más alto (0,98): se amplía por arriba.
# Cambio hecho DESPUÉS de mirar (2026-12-09); F03.16 y F03.17.TUSZ siguen con la rejilla de arriba.
REJILLA_UMBRAL_RAMA_DEV = REJILLA_UMBRAL_RAMA + (0.99, 0.995, 0.998, 0.999)
# Detector general: la misma rejilla que en F03.10.TUSZ (reentrenado con casi crisis: notas más bajas) y la de
# F03.07.TUSZ para los clips seguidos (clips de 12 s: 12 a 60 s de evidencia).
REJILLA_UMBRAL_GENERAL = REJILLA_UMBRAL_REENTRENO
REJILLA_SEGUIDOS_GENERAL = REJILLA_SEGUIDOS
REJILLA_FUSION = REJILLA_FUSION_S       # 0, 30 y 60 s: avisos más juntos que esto se cuentan como uno

# ---- Cómo se elige ----
# Con como mucho CRITERIO falsas alarmas cada 24 h (en los otros 11 pacientes), la regla que más ausencias avisa.
# Empate -> menos falsas alarmas -> la más sencilla (menos clips seguidos, menos fusión) -> el umbral más alto.
# Se enseñan también ≤ 6 y ≤ 24, como en el resto de la Fase 3.
CRITERIO = MAX_FALSAS_24H               # 12 al día
LIMITES_FALSAS_24H = _LIMITES           # (6, 12, 24)

# ---- Qué cuenta como falsa alarma ----
# Una alarma que no toca ninguna crisis anotada. Si toca una DESCARGA DUDOSA (posible punta-onda sin anotar, F03.14.TUSZ)
# no se sabe si es falsa: en la cifra PRINCIPAL no cuenta como falsa (igual que en F03.15.TUSZ los 💤 dudosos quedaban
# fuera) y al lado se da siempre la cifra contándolas como falsas.
VARIANTES_DUDOSAS = ('sin dudosas', 'con dudosas')

# Una alarma que dura más de 5 min se parte en trozos de 5 min, y cada trozo cuenta como una alarma. Con la cuenta
# "any-overlap", una alarma que no se apagara nunca avisaría todas las crisis sin ninguna falsa alarma: troceada, estar
# siempre sonando cuesta falsas alarmas. 5 min es mucho más que cualquier crisis de estos pacientes (las ausencias duran
# segundos), así que a una alarma normal no le afecta. Se aplica igual a los dos detectores. Además se da el % del
# tiempo que cada detector pasa sonando.
DURACION_MAX_ALARMA_S = 300

# ---- La unión ----
# En la práctica, el detector de ausencias iría JUNTO al general: suena si suena cualquiera de los dos. Las falsas
# alarmas de los dos se suman, así que las reglas de LOS DOS se eligen juntas (con los otros 11, como siempre): cada
# regla del de ausencias se prueba con cada regla del general de esta rejilla reducida (fijada antes de mirar).
# (Cambio del 2026-12-09, después de mirar: con la regla oficial del general fija, en estos pacientes el general solo ya
#  daba ~43 falsas alarmas al día y ninguna unión podía cumplir ≤ 24: la unión salía vacía.)
UNION = 'general + ausencias'
REJILLA_UNION_UMBRAL_GENERAL = (0.40, 0.50, 0.55, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95)
REJILLA_UNION_SEGUIDOS_GENERAL = (1, 2, 3)
REJILLA_UNION_FUSION_GENERAL = (60,)

# ---- Comprobaciones ----
COMPROBAR_CLIPS = 2000                  # clips con los que se comprueba que un modelo es el de su notebook
TOLERANCIA_NOTAS = 1e-4                 # diferencia máxima aceptable (la GPU puede mover algún decimal lejano)
# F03.18.TUSZ: la red puntúa en la GPU en lotes distintos (y los clips de 4 s salen de los de 12 s): las notas pueden
# cambiar en el 4.º decimal. Se pide que el 99 % de los clips difiera como mucho en esto (no cambia ninguna alarma).
TOLERANCIA_NOTAS_PRACTICA = 0.01
