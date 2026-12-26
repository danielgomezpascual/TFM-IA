"""La regla de la SEGUNDA ronda de mejoras de la clasificación (Fase 5, 🏥 TUSZ): F05.14 en adelante.

Motivo para cambiar: que cambie la regla para aceptar las mejoras que reentrenan la red.

Fijada el 2026-12-19, ANTES de entrenar nada, pero DESPUÉS de ver fallar las dos pruebas de la primera ronda (F05.11 y
F05.12). Hay que declararlo en la memoria. Es la de regla_mejora.py con dos cambios, los dos más exigentes:
    - el intervalo es del 98,75 % (= 1 - 0,05 / 4), porque ya son hasta 4 pruebas: 2 de la primera ronda y 2 de esta
    - condición nueva e): ganar también a la red GEMELA, entrenada igual pero sin la idea nueva. Volver a entrenar ya
      cambia la nota por azar (y el preentreno no es el de F05.08): sin la gemela no se sabría a qué se debe la mejora.
Parada: MAX_PRUEBAS_RONDA_2 pruebas (canales y más preentreno), una variante de cada una, sin buscar ajustes.
"""

import pandas as pd

from tfm_comun.clasificacion import regla_mejora as REGLA
from tfm_comun.clasificacion.juzgar_mejora import ausencias_acertadas, diferencia

MAX_PRUEBAS_RONDA_2 = 2
NIVEL_INTERVALO_RONDA_2 = 1 - 0.05 / (REGLA.MAX_PRUEBAS + MAX_PRUEBAS_RONDA_2)


def _texto(v):
    return f'{v:+.3f}'.replace('.', ',')


def juzgar_con_gemela(nuevo, partida, gemela, clip_inicio, clip_desplazados):
    """(tabla de condiciones, se_acepta). nuevo, partida y gemela: {clip: notas} con las mismas crisis."""
    nivel = NIVEL_INTERVALO_RONDA_2
    d, desde, hasta = diferencia(nuevo[clip_inicio], partida[clip_inicio], nivel)
    dd, desde_d, hasta_d = diferencia(nuevo[clip_desplazados], partida[clip_desplazados], nivel)
    dg, desde_g, hasta_g = diferencia(nuevo[clip_inicio], gemela[clip_inicio], nivel)
    perdidas = ausencias_acertadas(partida[clip_inicio]) - ausencias_acertadas(nuevo[clip_inicio])
    filas = [
        (f'a) sube al menos {_texto(REGLA.MEJORA_MINIMA)}', _texto(d), d >= REGLA.MEJORA_MINIMA),
        ('b) no es suerte (intervalo por encima de 0)', f'[{_texto(desde)}, {_texto(hasta)}]', desde > 0),
        (f'c) no pierde más de {REGLA.MAX_AUSENCIAS_PERDIDAS} ausencias',
         f'pierde {perdidas}' if perdidas > 0 else f'gana {-perdidas}' if perdidas < 0 else 'las mismas',
         perdidas <= REGLA.MAX_AUSENCIAS_PERDIDAS),
        ('d) no empeora con los clips desplazados', f'{_texto(dd)} [{_texto(desde_d)}, {_texto(hasta_d)}]', hasta_d >= 0),
        ('e) gana también a la red gemela', f'{_texto(dg)} [{_texto(desde_g)}, {_texto(hasta_g)}]', dg > 0),
    ]
    tabla = pd.DataFrame(filas, columns=['condición', 'resultado', 'cumple']).set_index('condición')
    tabla['cumple'] = tabla.cumple.astype(bool)
    return tabla, bool(tabla.cumple.all())
