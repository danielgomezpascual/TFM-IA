"""
Cómo se recuperan las redes elegidas en 🏥 TUSZ (la GRU de F03.04.TUSZ y la DCRNN de F03.05.TUSZ): su carpeta, sus notas
guardadas, su normalización y sus ajustes. Es lo que hacía F03.06.TUSZ dentro del notebook; aquí, una sola vez.

Motivo para cambiar: que cambie dónde se guardan las redes de F03.03-F03.05.TUSZ o cómo se identifican (huella).
"""

from tfm_comun.red.general.parametros import ARQUITECTURA, ARQUITECTURA_DCRNN, PELDANOS_DCRNN, PELDANOS_GRU


def receta_gru(peldano, ruta_f0303, ruta_f0304, corpus='tusz'):
    """Todo lo que pide redes_de_examen() para la GRU de un peldaño de F03.04.TUSZ (p0_base es la de F03.03.TUSZ)."""
    r = PELDANOS_GRU[peldano]
    base = peldano == 'p0_base'
    return {'arquitectura': ARQUITECTURA,
            'carpeta': (ruta_f0303 / 'redes') if base else (ruta_f0304 / 'redes' / peldano),
            'notas': (ruta_f0303 / f'notas_{corpus}.csv') if base else (ruta_f0304 / f'notas_{peldano}_{corpus}.csv'),
            'normalizacion': r['normalizacion'], 'ajustes': r['ajustes'],
            'fraccion_validacion': r['fraccion_validacion'], 'con_medias': False, 'con_partida': False,
            'etiqueta_partida': None}


def receta_dcrnn(peldano, ruta_f0305, corpus='tusz'):
    """Lo mismo para la DCRNN de un peldaño de F03.05.TUSZ (con la huella del preentreno, si empezó preentrenada)."""
    r = PELDANOS_DCRNN[peldano]
    etiqueta = None
    if r['preentreno'] is not None:
        from tfm_comun.red.preentreno_clips.almacen import leer_codificador
        if r['preentreno'] == 'paciente':
            etiqueta = leer_codificador()['origen'].get('huella')
        else:
            etiqueta = leer_codificador(ruta_f0305 / 'preentreno_global' / 'codificador_dcrnn_global.pt')['origen'].get('huella')
    return {'arquitectura': ARQUITECTURA_DCRNN, 'carpeta': ruta_f0305 / 'redes' / peldano,
            'notas': ruta_f0305 / f'notas_{peldano}_{corpus}.csv', 'normalizacion': r['normalizacion'],
            'ajustes': r['ajustes'], 'fraccion_validacion': r['fraccion_validacion'],
            'con_medias': r['normalizacion'] == 'paciente', 'con_partida': r['preentreno'] is not None,
            'etiqueta_partida': etiqueta}


def argumentos_redes(receta):
    """Los argumentos con nombre de redes_de_examen() que salen de la receta."""
    return {'ajustes': receta['ajustes'], 'fraccion_validacion': receta['fraccion_validacion'],
            'con_medias': receta['con_medias'], 'con_partida': receta['con_partida'],
            'etiqueta_partida': receta['etiqueta_partida']}
