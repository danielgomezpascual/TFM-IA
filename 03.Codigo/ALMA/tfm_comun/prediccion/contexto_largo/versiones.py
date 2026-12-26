"""
La tabla de medidas que ve XGBoost en cada versión.

Motivo para cambiar: que cambie qué se le cuenta al modelo sobre los minutos anteriores.

    A: las 160 medidas del minuto actual (nivel y variación de 5 bandas en 16 canales), las de F03.02.CHB
    B: A + media de los últimos 10 min + media de los últimos 30 min + cuánto se aparta el minuto actual de esos 30
    C: A + cuánto se aparta el minuto actual de lo normal del niño (la mediana de la última hora)
    D: A + lo de B + lo de C + las medidas de sueño
Si a un clip le falta toda la historia, su contexto es él mismo y la diferencia es 0. Así el hueco no se ve como una casilla
vacía, que delataría "aquí falta historia".
"""

import numpy as np

from tfm_comun.linea_base.medidas_clip import nombres_medidas
from tfm_comun.prediccion.contexto_largo.minutos import N_NIVEL, SUENO


def medidas_sueno(h):
    """Las 12 medidas de sueño: cómo ha estado en 10 y 30 min, cuánto se ha movido y cuánto se aparta de su última hora."""
    return np.concatenate([h['sueno_corto'], h['sueno_largo'], h['sueno_mueve'], h['sueno_corto'] - h['sueno_normal']], axis=1)


def nombres_sueno():
    return [f'{q}_{s}' for q in ('ultimos10', 'ultimos30', 'se_mueve30', 'frente_a_normal') for s in SUENO]


def _rellenar(x, ahora):
    return np.where(np.isfinite(x), x, ahora)


def tablas(m160, h):
    """({version: array (clips, medidas)}, {version: nombres}). m160: las 160 del minuto actual. h: historia_de_todos()."""
    ahora = m160[:, :N_NIVEL]
    corto, largo, normal = (_rellenar(h[f'nivel_{q}'], ahora) for q in ('corto', 'largo', 'normal'))
    bandas = [n.removeprefix('nivel_') for n in nombres_medidas()[:N_NIVEL]]
    contexto = np.concatenate([corto, largo, ahora - largo], axis=1)
    nombres_contexto = [f'{q}_{b}' for q in ('media10', 'media30', 'ahora_menos_media30') for b in bandas]
    frente_normal, nombres_normal = ahora - normal, [f'ahora_menos_normal_{b}' for b in bandas]
    a = nombres_medidas()
    x = {'A': m160, 'B': np.concatenate([m160, contexto], axis=1), 'C': np.concatenate([m160, frente_normal], axis=1),
         'D': np.concatenate([m160, contexto, frente_normal, medidas_sueno(h)], axis=1)}
    return ({k: v.astype(np.float32) for k, v in x.items()},
            {'A': a, 'B': a + nombres_contexto, 'C': a + nombres_normal, 'D': a + nombres_contexto + nombres_normal + nombres_sueno()})


def familias(nombres):
    """La familia de cada medida, para ver en qué se fija el modelo."""
    def de(n):
        if n in set(nombres_sueno()):
            return 'sueño'
        if n.startswith('ahora_menos_normal'):
            return 'frente a lo normal'
        if n.startswith(('media10', 'media30', 'ahora_menos_media30')):
            return 'últimos 10 y 30 min'
        return 'minuto actual'
    return [de(n) for n in nombres]
