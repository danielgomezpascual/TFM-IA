"""
Leer los EDF de un niño y dibujar todas sus ventanas (en memoria: en disco ocuparían unos 14 GB entre todos los niños).

Motivo para cambiar: que cambie cómo se leen los EDF para la red de Truong.

Sin filtrar, como él. La única limpieza es quitar el pitido de máquina que F02.04.CHB encontró en algún niño: lo delataría.
"""

import numpy as np

from tfm_comun.adaptador.agujas import quitar_agujas
from tfm_comun.dataset.chbmit.edf import leer_edf
from tfm_comun.prediccion.truong import parametros as P
from tfm_comun.prediccion.truong.espectro import dibujar
from tfm_comun.pruebas_entrada.canales import bipolares_chbmit

FS = 256
A_LA_VEZ = 64      # ventanas que se dibujan de golpe (memoria)


def dibujar_ventanas(ventanas, canales, ruta_edf_de, agujas_hz=(), progreso=None):
    """Los dibujos de las ventanas de un niño, en su orden: uint8 (ventanas, canales, 59, 114).

    ventanas: tabla con índice 0..n-1, 'file' e 'inicio_s'. Si un EDF no se puede leer, se para: sin él el examen no sería el mismo.
    """
    largo = P.VENTANA_S * FS
    columnas = (largo - P.TROZO_MUESTRAS) // P.SALTO_MUESTRAS + 1
    salida = np.empty((len(ventanas), len(canales), columnas, sum(b - a for a, b in P.BINS_HZ)), dtype=np.uint8)
    grupos = ventanas.groupby('file').indices.items()
    for fichero, filas in (grupos if progreso is None else progreso(grupos, desc='EDF', leave=False)):
        inicios = ventanas.inicio_s.to_numpy(float)[filas]
        raw = leer_edf(ruta_edf_de[fichero], inicios.min(), inicios.max() + P.VENTANA_S + 1)
        assert raw.info['sfreq'] == FS, f'{fichero}: {raw.info["sfreq"]} Hz (se esperaban {FS})'
        senal, validos = bipolares_chbmit(raw, canales)
        assert validos.all(), f'{fichero}: faltan canales {[c for c, v in zip(canales, validos) if not v]}'
        senal = (senal * 1e6).astype(np.float32)
        if len(agujas_hz):
            senal = quitar_agujas(senal, FS, agujas_hz)
        desde = np.rint(inicios * FS).astype(int) - raw.first_samp
        desde = np.clip(desde, 0, senal.shape[1] - largo)                  # el redondeo del último segundo del fichero
        for i in range(0, len(filas), A_LA_VEZ):
            salida[filas[i:i + A_LA_VEZ]] = dibujar(np.stack([senal[:, a:a + largo] for a in desde[i:i + A_LA_VEZ]]))
    return salida
