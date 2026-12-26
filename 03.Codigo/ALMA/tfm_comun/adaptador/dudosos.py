"""
Qué clips 💤 de 🏥 TUSZ tocan una descarga dudosa (posible punta-onda sin anotar): columna 'dudoso' del adaptador.

Motivo para cambiar: que cambie en qué clips se mira si hay descargas dudosas.

En sencillo: en algunos ficheros sin crisis anotada hay brotes de punta-onda a ~3 Hz en todos los canales, iguales a
una ausencia (F04.15.TUSZ). Si esos trozos entran en el 💤 de ENTRENAMIENTO, a la red se le enseña "esto no es
crisis" justo con lo que más se parece a una ausencia: aprende a callarse ante las ausencias. El adaptador solo los
MARCA (dudoso = True); F02.06.TUSZ los quita del 💤 de entrenamiento. En el examen se quedan: es la vida real.

La regla es la de la rama de ausencias (tfm_comun/deteccion/ausencias/dudosos.py): potencia de 2-4 Hz al menos 10
veces la del minuto de alrededor, en al menos la mitad de los canales, durante al menos 2 s seguidos. Se mira sobre
la señal, nunca sobre lo que dice un modelo.
"""

import numpy as np

from tfm_comun.adaptador.canales import elegir_canales
from tfm_comun.deteccion.ausencias.dudosos import descargas_senal, tocan

CORPUS_CON_DUDOSOS = ('tusz',)          # en 🧒 CHB-MIT no se busca (no hay ausencias)


def marcar_dudosos(senal, corpus, clase, cortes, fs, clip_s):
    """Máscara (clips,) de los clips del tramo que tocan una descarga dudosa.

    Parámetros:
        senal: la matriz del tramo (cargar_tramo()). corpus, clase: los del tramo (solo se mira el 💤 de 🏥 TUSZ).
        cortes: tabla de cortes del tramo ('desde_s' dentro del tramo). fs: Hz. clip_s: duración del clip.
    Devuelve:
        Array booleano, todo False si el tramo no es 💤 de 🏥 TUSZ.
    """
    if corpus not in CORPUS_CON_DUDOSOS or clase != 'interictal' or cortes.empty:
        return np.zeros(len(cortes), dtype=bool)
    tramos = descargas_senal(elegir_canales(senal, corpus), fs)        # en segundos DENTRO del tramo
    return tocan(cortes.desde_s.to_numpy(), clip_s, tramos)
