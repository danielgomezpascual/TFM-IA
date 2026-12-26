"""
Dibujar puntas de un EDF para mirarlas con los propios ojos: ¿lo que cuenta el contador parecen puntas?

Motivo para cambiar: que cambie cómo se enseñan las puntas.
"""

import matplotlib.pyplot as plt
import numpy as np

from tfm_comun.dataset.chbmit.canales import CANALES_COMUNES_CHBMIT as CANALES
from tfm_comun.prediccion.neurologo.puntas import buscar_puntas
from tfm_comun.pruebas_entrada.filtros import filtrar_banda
from tfm_comun.pruebas_entrada.lectura import FS, leer_trozo
from tfm_comun.visual.colores import COLORES_ESQUEMA


def dibujar_puntas(ruta_edf, titulo, agujas_hz=(), desde_s=0, segundos=1800, cuantas=6, semilla=42):
    """Seis puntas elegidas AL AZAR (no las más bonitas), con 1 s a cada lado. En rojo, los canales donde se ven."""
    senal, validos, leido = leer_trozo('chbmit', ruta_edf, desde_s, desde_s + segundos)
    limpia = filtrar_banda(senal, FS, 'estrecha', validos, agujas_hz)[:len(CANALES)]
    puntas = buscar_puntas(limpia, FS)
    elegidas = np.random.default_rng(semilla).choice(len(puntas), min(cuantas, len(puntas)), replace=False) if puntas else []
    fig, ejes = plt.subplots(1, cuantas, figsize=(16, 5.2), sharey=True)
    for ax in ejes[len(elegidas):]:
        ax.set_visible(False)
    s = int(FS)
    for ax, k in zip(ejes, sorted(elegidas)):
        m, vistos = puntas[k]
        a = max(m - s, 0)
        trozo = limpia[:, a:m + s]
        t = (np.arange(trozo.shape[1]) + a - m) / FS
        for c in range(len(CANALES)):
            ax.plot(t, np.clip(trozo[c] / 150, -1.5, 1.5) - c, lw=0.8, color=COLORES_ESQUEMA['rojo' if c in vistos else 'negro'])
        ax.set_title(f'minuto {(leido + m / FS) / 60:.1f}'.replace('.', ','), fontsize=10)
        ax.set_xlabel('segundos')
    ejes[0].set_yticks(-np.arange(len(CANALES)), CANALES)
    fig.suptitle(f'{titulo}: {len(elegidas)} puntas al azar de las {len(puntas)} de {segundos // 60} minutos', x=0.01, ha='left')
    fig.tight_layout()
    return fig
