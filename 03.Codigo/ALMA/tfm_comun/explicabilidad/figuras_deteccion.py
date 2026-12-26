"""Las figuras de F06.01.TUSZ: en qué se fija el detector.

Motivo para cambiar: que cambie cómo se dibuja la explicación de la detección.

    dibujar_momento()  -> el EEG de 12 s con el mapa encima, cuánto pesa cada canal y, si se pide, la cabeza.
    dibujar_firma()    -> las tres medidas de la firma de punta-onda alrededor de una ausencia.
    dibujar_barras()   -> cuánto empuja cada grupo de medidas, en cada caso.
    dibujar_perfil()   -> qué segundos y qué zonas pesan más.
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

from tfm_comun.dataset.canales import CANALES_BIPOLARES_COMUNES as CANALES
from tfm_comun.deteccion.continuo import parametros as PC
from tfm_comun.explicabilidad.figuras_crisis import cabecera, dibujar_lineas
from tfm_comun.visual.colores import BORDES_CLASE, COLORES_CLASE, COLORES_ESQUEMA
from tfm_comun.visual.tipografia import ESTILO_TIMES

NEGRO, ROJO, GRIS = COLORES_ESQUEMA['negro'], COLORES_ESQUEMA['rojo'], COLORES_ESQUEMA['gris']
MAPA_ROJO = LinearSegmentedColormap.from_list('calma_crisis', [(0, '#6f7f8f'), (0.5, '#ffffff'), (0.75, '#f0a3a0'), (1, ROJO)])  # el blanco, justo en el cero


def _limpiar(eje):
    eje.spines[['top', 'right']].set_visible(False)


def _figura(titulo, subtitulo, ancho, alto, *rejilla, **ajustes):
    """La figura y sus ejes, con la misma cabecera que las demás de la Fase 6."""
    fig, ejes = plt.subplots(*rejilla, figsize=(ancho, alto), layout='constrained', **ajustes)
    fig.get_layout_engine().set(rect=(0, 0, 1, 1 - 0.95 / alto))
    cabecera(fig, titulo, subtitulo)
    return fig, ejes


def dibujar_momento(senal, fs, mapa, marcas, titulo, subtitulo, tope, segundo=0.0, con_cabeza=True, modelo='el detector', hacia=('calma', 'crisis'), por_columna=1):
    """senal: (16, muestras). mapa: (16, 12) puntos. marcas: (16, 12) True donde TUSZ marcó crisis. tope: el rojo más fuerte de la escala.
    con_cabeza=False: sin la cabeza, para cuando ya sale en otra figura. hacia: (en contra, a favor), lo que significa cada color.
    por_columna: cuántos segundos dura cada columna del mapa."""
    n, segundos = mapa.shape
    norma, por_canal = TwoSlopeNorm(0, -tope, tope), mapa.sum(axis=1)
    with plt.rc_context(ESTILO_TIMES):
        anchos = [3.3, 1.35, 1.15] if con_cabeza else [3.3, 1.15]
        fig, (eeg, *cabeza, barras) = _figura(titulo, subtitulo, 2.65 * sum(anchos), 7.4, 1, len(anchos), width_ratios=anchos)
        # 1) El EEG con el mapa encima
        imagen = eeg.imshow(mapa, cmap=MAPA_ROJO, norm=norma, aspect='auto', extent=(0, segundos, n - 0.5, -0.5), alpha=0.85, interpolation='nearest')
        escala = 0.45 / max(np.percentile(np.abs(senal), 99.5), 1e-6)
        t = np.arange(senal.shape[1]) / fs / por_columna
        for i in range(n):
            eeg.plot(t, i - np.clip(senal[i] * escala, -0.9, 0.9), color=NEGRO, lw=0.6)
            for s in np.flatnonzero(marcas[i]):
                eeg.plot([s, s + 1], [i + 0.46] * 2, color=BORDES_CLASE['ictal'], lw=2.6, solid_capstyle='butt')
        eeg.set(yticks=range(n), yticklabels=CANALES, xticks=range(0, segundos + 1, 2), xticklabels=[f'{segundo + s * por_columna:.0f}' for s in range(0, segundos + 1, 2)],
                xlabel='segundo del fichero', xlim=(0, segundos), ylim=(n - 0.5, -0.6))
        eeg.set_title(f'El EEG y dónde se fija {modelo}' + ('  (raya fucsia: crisis según TUSZ)' if marcas.any() else ''), fontsize=12)
        fig.colorbar(imagen, ax=eeg, location='bottom', shrink=0.6, aspect=40, pad=0.01, label=f'empuja hacia {hacia[0]}  ←  puntos  →  empuja hacia {hacia[1]}')
        # 2) La cabeza: cada canal es la línea entre sus dos electrodos
        for eje in cabeza:
            dibujar_lineas(eje, por_canal, CANALES, ROJO)
            eje.set_title('En la cabeza (más grueso, más pesa)', fontsize=12)
        # 3) Cuánto pesa cada canal
        marcado = marcas.any(axis=1)
        barras.barh(range(n), por_canal, color=[ROJO if v > 0 else GRIS for v in por_canal])
        barras.axvline(0, color=NEGRO, lw=0.8)
        barras.set(yticks=range(n), yticklabels=CANALES, ylim=(n - 0.5, -0.6), xlabel='puntos')
        for texto, m in zip(barras.get_yticklabels(), marcado):
            texto.set(color=BORDES_CLASE['ictal'] if m else NEGRO, fontweight='bold' if m else 'normal')
        barras.set_title('Por canal' + ('  (fucsia: TUSZ)' if marcado.any() else ''), fontsize=12)
        _limpiar(barras)
    return fig


def dibujar_firma(segundos, medidas, liston_sincronia, crisis, alarma, titulo, subtitulo, senal=None, fs=None):
    """segundos: (n,). medidas: {'energia', 'pico', 'sincronia'}, cada una (n,). crisis: [(inicio, fin)]. alarma: (inicio, fin).
    senal: (muestras,) de un canal en esos mismos segundos, para ver el ritmo."""
    paneles = [('energia', 'canales con mucha más\nenergía a 2-4 Hz (%)', PC.FIRMA_FRACCION_CANALES), ('pico', 'canales con el pico\nen 2-4 Hz (%)', PC.FIRMA_FRACCION_CANALES),
               ('sincronia', 'sincronía entre\ncanales (%)', liston_sincronia)]
    with plt.rc_context(ESTILO_TIMES):
        fig, ejes = _figura(titulo, subtitulo, 13, 8.8 if senal is not None else 6.8, 4 if senal is not None else 3, 1, sharex=True)
        if senal is not None:
            ejes[0].plot(segundos[0] + np.arange(len(senal)) / fs, senal, color=NEGRO, lw=0.8)
            ejes[0].set_ylabel('EEG de un\ncanal (µV)')
        for eje, (m, nombre, liston) in zip(ejes[-3:], paneles):
            eje.step(segundos, 100 * medidas[m], where='post', color=NEGRO, lw=1.4)
            pasa = np.asarray(medidas[m]) >= liston
            eje.bar(np.asarray(segundos)[pasa], 100 * np.asarray(medidas[m])[pasa], width=1, align='edge', color=ROJO, alpha=0.35)
            eje.axhline(100 * liston, color=ROJO, ls=':', lw=1.4)
            eje.set(ylabel=nombre, ylim=(0, 105))
        for eje in ejes:
            for a, b in crisis:
                eje.axvspan(a, b, facecolor=COLORES_CLASE['ictal'], alpha=0.35, zorder=0)
            _limpiar(eje)
        ejes[0].axvline(alarma[0], color=ROJO, lw=2)
        ejes[0].text(alarma[0], 1.02, ' empieza la alarma', transform=ejes[0].get_xaxis_transform(), color=ROJO, fontweight='bold')
        ejes[-1].set(xlabel='segundo del fichero  (fucsia: ausencias según TUSZ · línea de puntos: el listón de cada medida)', xlim=(segundos[0], segundos[-1] + 1))
    return fig


def dibujar_barras(tabla, titulo, colores, xlabel='puntos: hacia calma  ←   →  hacia crisis'):
    """tabla: filas = grupos de medidas, columnas = casos. colores: uno por columna."""
    with plt.rc_context(ESTILO_TIMES):
        fig, eje = plt.subplots(figsize=(11, 0.75 * len(tabla) + 1.6), layout='constrained')
        alto = 0.8 / tabla.shape[1]
        for j, c in enumerate(tabla.columns):
            eje.barh(np.arange(len(tabla)) + (j - (tabla.shape[1] - 1) / 2) * alto, tabla[c], height=alto * 0.92, color=colores[j], label=c)
        eje.axvline(0, color=NEGRO, lw=0.9)
        eje.set(yticks=range(len(tabla)), yticklabels=tabla.index, xlabel=xlabel)
        eje.invert_yaxis()
        eje.set_title(titulo, fontsize=14, fontweight='bold')
        eje.legend(frameon=False)
        _limpiar(eje)
    return fig


def dibujar_perfil(por_segundo, por_zona, titulo):
    """por_segundo, por_zona: tablas (segundos o zonas, casos), en % de lo que baja al taparlo todo."""
    colores = [ROJO, NEGRO, GRIS, '#c98a8a']
    with plt.rc_context(ESTILO_TIMES):
        fig, (a, b) = plt.subplots(1, 2, figsize=(14, 4.4), width_ratios=[1.5, 1], layout='constrained')
        for j, c in enumerate(por_segundo.columns):
            a.plot(por_segundo.index, por_segundo[c], color=colores[j], marker='o', lw=1.8, label=c)
        a.axhline(0, color=GRIS, lw=0.8)
        a.set(xlabel='segundo dentro de los 12 s (12 = el último, justo antes de contestar)', ylabel='% de la nota que se pierde', xticks=list(por_segundo.index), title='Al tapar 1 segundo entero')
        a.legend(frameon=False)
        ancho = 0.8 / por_zona.shape[1]
        for j, c in enumerate(por_zona.columns):
            b.bar(np.arange(len(por_zona)) + (j - (por_zona.shape[1] - 1) / 2) * ancho, por_zona[c], width=ancho * 0.92, color=colores[j])
        b.axhline(0, color=GRIS, lw=0.8)
        b.set(xticks=range(len(por_zona)), xticklabels=[z.replace(' ', '\n') for z in por_zona.index], title='Al tapar una zona entera')
        for eje in (a, b):
            _limpiar(eje)
        fig.suptitle(titulo, fontsize=15, fontweight='bold')
    return fig
