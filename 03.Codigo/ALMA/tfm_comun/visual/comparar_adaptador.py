"""
Figuras del visor para comparar la señal ORIGINAL con la que sale del ADAPTADOR.

Motivo para cambiar: que cambie cómo se enseña esa comparación. Solo dibuja: los datos llegan ya calculados.
    - figura_original_adaptador(): los 16 canales, original a la izquierda y adaptador a la derecha, a la misma escala.
    - figura_log_fft(): lo que recibe la red: cuánto hay de cada ritmo (1-40 Hz) en cada segundo de cada canal.
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from tfm_comun.visual.colores import COLORES_ESQUEMA, COLORES_ETIQUETA
from tfm_comun.visual.tipografia import ESTILO_TIMES

NEGRO, ROJO, GRIS = COLORES_ESQUEMA['negro'], COLORES_ESQUEMA['rojo'], COLORES_ESQUEMA['gris']
MAPA_NIVEL = LinearSegmentedColormap.from_list('nivel', ['white', '#e8b4b0', ROJO, NEGRO])
CANALES_POR_CADENA = 4   # los 16 canales comunes son 4 cadenas de 4


def centrar(senal_uv):
    """Quita a cada canal su nivel medio (mediana), solo para dibujar: la señal cruda puede ir muy lejos del 0."""
    return senal_uv - np.median(senal_uv, axis=-1, keepdims=True)


def figura_original_adaptador(paneles, canales, inicio_s, duracion_s, crisis, escala_uv, titulo=''):
    """Los mismos canales en uno o dos paneles, con la misma escala. A la derecha de cada canal, su recorrido en µV.

    Parámetros:
        paneles: lista de (nombre, senal_uv, fs, color); la señal, (16 x muestras) en µV.
        canales: nombre de los 16 canales. crisis: tabla de crisis_del_fichero().
        inicio_s, duracion_s: la ventana. escala_uv: µV entre canales.
    El recorrido es la distancia entre el punto más alto y el más bajo del canal en la ventana.
    """
    n = len(canales)
    with plt.rc_context(ESTILO_TIMES):
        fig, ejes = plt.subplots(1, len(paneles), figsize=(15, 0.42 * n + 1.8), squeeze=False)
        for ax, (nombre, senal, fs, color) in zip(ejes[0], paneles):
            senal = centrar(np.asarray(senal, dtype=float))
            tiempo = inicio_s + np.arange(senal.shape[1]) / fs
            for k in range(n):
                ax.plot(tiempo, senal[k] - k * escala_uv, color=color, lw=0.6)
                ax.text(1.005, -k * escala_uv, f'{np.ptp(senal[k]):,.0f} µV'.replace(',', '.'), fontsize=8,
                        transform=ax.get_yaxis_transform(), va='center', color=color)
            for k in range(CANALES_POR_CADENA, n, CANALES_POR_CADENA):
                ax.axhline(-(k - 0.5) * escala_uv, color=ROJO, lw=0.5, alpha=0.5)
            _marcar_crisis(ax, crisis, inicio_s, inicio_s + duracion_s, sombrear=True)

            ax.set_yticks(-np.arange(n) * escala_uv, canales, fontsize=9)
            ax.set_ylim(-(n - 0.2) * escala_uv, 1.3 * escala_uv)
            ax.set_xlim(inicio_s, inicio_s + duracion_s)
            ax.set_xlabel('tiempo desde el inicio del fichero (s)')
            ax.set_title(nombre, loc='left', fontsize=11, fontweight='bold', color=color)
            ax.grid(axis='x', color=GRIS, lw=0.3, alpha=0.5)
            for lado in ('top', 'right', 'left'):
                ax.spines[lado].set_visible(False)
        fig.suptitle(f'{titulo} · {escala_uv} µV entre canales · a la derecha, recorrido de cada canal', x=0.01,
                     ha='left', fontsize=12)
        fig.tight_layout()
    return fig


def figura_log_fft(lfft, canales, inicio_s, crisis, normalizacion='ninguna', titulo=''):
    """Lo que recibe la red: una columna por segundo y, dentro de cada canal, sus frecuencias (1 Hz abajo, 40 arriba).

    Parámetros:
        lfft: (segundos, 16, 40), de adaptar_ventana(), normalizada o no. NaN (canal sin señal) = gris.
        normalizacion: 'ninguna' (log10 de la amplitud: más oscuro = más) u otra (rojo = más de lo normal; gris = menos).
    """
    segundos, n, n_frec = lfft.shape
    # Cada canal ocupa n_frec filas, con las frecuencias bajas abajo; el primer canal queda arriba
    imagen = np.concatenate([lfft[:, k, ::-1].T for k in range(n)], axis=0)
    if normalizacion == 'ninguna':
        bajo, alto = np.nanpercentile(imagen, [2, 99.5]) if np.isfinite(imagen).any() else (0, 1)
        mapa, texto = MAPA_NIVEL.copy(), 'log10 de la amplitud (más oscuro = más)'
    else:
        alto = max(float(np.nanpercentile(np.abs(imagen), 99)), 1e-3)
        bajo, mapa, texto = -alto, plt.get_cmap('RdGy_r').copy(), 'rojo = más de lo normal · gris = menos'
    mapa.set_bad('#d9d9d9')

    with plt.rc_context(ESTILO_TIMES):
        fig, ax = plt.subplots(figsize=(15, 8))
        dibujo = ax.imshow(imagen, aspect='auto', cmap=mapa, vmin=bajo, vmax=alto, interpolation='nearest',
                           extent=(inicio_s, inicio_s + segundos, n * n_frec, 0))
        for k in range(1, n):
            fuerte = k % CANALES_POR_CADENA == 0
            ax.axhline(k * n_frec, color=ROJO if fuerte else 'white', lw=1.6 if fuerte else 1)
        _marcar_crisis(ax, crisis, inicio_s, inicio_s + segundos, sombrear=False)
        ax.set_yticks((np.arange(n) + 0.5) * n_frec, canales, fontsize=9)
        ax.set_xlim(inicio_s, inicio_s + segundos)
        ax.set_xlabel('tiempo desde el inicio del fichero (s) · una columna por segundo')
        ax.set_title(f'{titulo} · en cada canal: 1 Hz abajo, 40 Hz arriba', loc='left', fontsize=12)
        fig.colorbar(dibujo, ax=ax, pad=0.01, fraction=0.025, label=texto)
        fig.tight_layout()
    return fig


def _marcar_crisis(ax, crisis, desde_s, hasta_s, sombrear):
    """Crisis que caen en la ventana: sombreadas (trazado) o solo con su inicio y su fin (mapa de colores)."""
    for c in crisis[(crisis.fin_s > desde_s) & (crisis.inicio_s < hasta_s)].itertuples():
        color = COLORES_ETIQUETA.get(c.tipo, 'black')
        a, b = max(c.inicio_s, desde_s), min(c.fin_s, hasta_s)
        if sombrear:
            ax.axvspan(a, b, color=color, alpha=0.15, lw=0)
            ax.text(a, 0.98, f' crisis {c.tipo}', color=color, fontsize=10, fontweight='bold', va='top',
                    transform=ax.get_xaxis_transform())
        else:
            for x in (c.inicio_s, c.fin_s):
                if desde_s < x < hasta_s:
                    ax.axvline(x, color=color, lw=2, ls='--')
