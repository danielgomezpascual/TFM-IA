"""Por qué saltó la firma de punta-onda en una ausencia (Fase 6).

Motivo para cambiar: que cambie qué se enseña de la firma. Las tres medidas las calcula deteccion/continuo/firma.py, las mismas que usa el detector.

    datos_firma()  -> lo que necesita dibujar_firma() (figuras_deteccion.py), alrededor de una ausencia.
"""

import numpy as np

from tfm_comun.dataset.canales import CANALES_BIPOLARES_COMUNES as CANALES
from tfm_comun.deteccion.ausencias.senal import limpiar_edf
from tfm_comun.deteccion.continuo.firma import medidas_por_segundo
from tfm_comun.deteccion.continuo.parametros import DESCARTE_INICIO_S
from tfm_comun.explicabilidad.casos import FIRMA
from tfm_comun.senal.remuestreo import FS_OBJETIVO

ANTES_S, DESPUES_S = 15, 25                   # cuánto EEG se enseña antes y después de la ausencia


def datos_firma(ruta_edf, fichero, inicio_s, fin_s, alarmas, crisis, liston_sincronia, canal):
    """alarmas y crisis: las tablas de todos los ficheros. canal: el número del canal que se dibuja arriba. None si la firma no avisó de esa ausencia."""
    toca = lambda t, a, b: t[(t.file == fichero) & (t.inicio_s < b) & (t.fin_s > a)]
    suyas = toca(alarmas, inicio_s, fin_s)
    suyas = suyas[suyas.quien == FIRMA]
    if suyas.empty:
        return None
    senal, fs, desde = limpiar_edf(ruta_edf)[0], int(FS_OBJETIVO), int(np.ceil(DESCARTE_INICIO_S))
    medidas = medidas_por_segundo(senal[:, desde * fs:])
    a, b = max(desde, int(inicio_s) - ANTES_S), min(desde + len(medidas['energia']), int(fin_s) + DESPUES_S)
    cerca = toca(crisis, a, b)
    return {'segundos': np.arange(a, b), 'medidas': {m: v[a - desde:b - desde] for m, v in medidas.items()}, 'liston_sincronia': liston_sincronia,
            'crisis': list(zip(cerca.inicio_s, cerca.fin_s)), 'alarma': (float(suyas.iloc[0].inicio_s), float(suyas.iloc[0].fin_s)),
            'subtitulo': f'{fichero} · arriba, el canal {CANALES[canal]} · avisa cuando las tres medidas se ponen rojas a la vez, unos segundos seguidos',
            'senal': senal[canal, a * fs:b * fs], 'fs': fs}
