"""Las figuras de la crisis en la cabeza (Fase 6): cómo se extiende, dónde mira el modelo, los ritmos y el cerebro 3D.

Motivo para cambiar: que cambie cómo se dibuja la crisis en la cabeza. Aquí no se calcula nada: los datos salen de propagacion.py.

    dibujar_extension()     -> una fila de cabezas: antes, al empezar, a los 2 s, a los 5 s...
    dibujar_tres_cabezas()  -> qué hace la crisis, dónde la marcó el anotador y dónde mira el modelo.
    dibujar_ritmos()        -> la nota del modelo y, debajo, cuánto sube cada ritmo.
    dibujar_cerebros()      -> el cerebro 3D de varias crisis, una por fila.

El peso del modelo NO se pinta en el cerebro 3D: sLORETA sirve para señales eléctricas, no para "importancia".
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

from tfm_comun.explicabilidad.propagacion import EL_DOBLE_DB, encendidos, por_electrodo
from tfm_comun.visual.cabeza import POSICIONES_1020, dibujar_contorno, dibujar_electrodos
from tfm_comun.visual.cerebro import MAPA_COLOR
from tfm_comun.visual.colores import BORDES_CLASE, COLORES_BANDA, COLORES_ESQUEMA
from tfm_comun.visual.mapa_cabeza import dibujar_mapa_cabeza
from tfm_comun.visual.tipografia import ESTILO_TIMES

NEGRO, ROJO, GRIS = COLORES_ESQUEMA['negro'], COLORES_ESQUEMA['rojo'], COLORES_ESQUEMA['gris']
FUCSIA = BORDES_CLASE['ictal']                # el color de las marcas de crisis en toda la Fase 6


def cabecera(fig, titulo, subtitulo):
    """Título en negro, línea roja y subtítulo en gris, con la misma separación sea cual sea el alto de la figura."""
    alto = fig.get_size_inches()[1]
    fig.text(0.02, 1 - 0.12 / alto, titulo, va='top', fontsize=16, fontweight='bold', color=NEGRO)
    fig.add_artist(plt.Line2D([0.02, 0.98], [1 - 0.50 / alto] * 2, color=ROJO, lw=1.8))
    fig.text(0.02, 1 - 0.57 / alto, subtitulo, va='top', fontsize=11, color=GRIS)


def _tope(valores):
    """El rojo más oscuro: el valor más alto, pero nunca menos de 6 dB, para que un cambio pequeño no parezca grande."""
    return max(6.0, float(np.nanpercentile(valores, 98)))


def _barra(fig, ejes, tope, texto='cuánto crece (dB) · gris: menos del doble', **donde):
    fig.colorbar(ScalarMappable(Normalize(EL_DOBLE_DB, tope), cmap=MAPA_COLOR), ax=ejes, extend='min', **donde).set_label(texto)


def dibujar_extension(extension, titulo, subtitulo):
    """extension: (canales x momentos) en dB. Todas las cabezas usan la misma escala, así que se pueden comparar."""
    tope, n = _tope(extension.to_numpy()), extension.shape[1]
    with plt.rc_context(ESTILO_TIMES):
        fig, ejes = plt.subplots(1, n, figsize=(max(9.0, 2.35 * n + 1.2), 4.1), squeeze=False)
        fig.subplots_adjust(left=0.02, right=0.98, top=0.68, bottom=0.10, wspace=0.08)
        for eje, momento in zip(ejes[0], extension):
            v = extension[momento].dropna()
            dibujar_mapa_cabeza(eje, por_electrodo(v).to_dict(), MAPA_COLOR, vmin=EL_DOBLE_DB, vmax=tope, marcar_maximo=v.max() >= EL_DOBLE_DB)
            eje.set_title(momento, fontsize=13, fontweight='bold', color=ROJO if momento == 'empieza' else NEGRO)
            cuantos, hay = encendidos(v)
            eje.text(0.5, -0.05, f'{cuantos} de {hay} canales\nal doble o más', ha='center', va='top', fontsize=11, transform=eje.transAxes)
        _barra(fig, ejes[0].tolist(), tope, 'cuánto crece (dB)', fraction=0.012, pad=0.015)
        cabecera(fig, titulo, subtitulo)
    return fig


def dibujar_lineas(eje, valores, canales, color):
    """Cada canal es la línea entre sus dos electrodos: más gruesa y oscura cuanto mayor es su valor. En gris, los negativos."""
    dibujar_contorno(eje)
    fuerza = np.asarray(valores, float) / max(float(np.abs(valores).max()), 1e-9)
    for c, p in zip(canales, fuerza):
        (x0, y0), (x1, y1) = (POSICIONES_1020[e] for e in c.split('-'))
        eje.plot([x0, x1], [y0, y1], color=color if p > 0 else GRIS, lw=1.2 + 11 * abs(p), alpha=0.2 + 0.8 * abs(p), solid_capstyle='round', zorder=1)
    dibujar_electrodos(eje, sorted({e for c in canales for e in c.split('-')}), fuente=8, color=NEGRO)


def dibujar_tres_cabezas(crece, ritmo, marca, peso, canales, titulo, subtitulo, modelo='el detector', en_contra='calma'):
    """Las tres, en los mismos segundos y canales.

    crece: {canal: dB} del ritmo que más sube. marca: qué parte de esos segundos está marcada cada canal (0-1).
    peso: un número por canal (+ empuja hacia crisis).
    """
    colores, marcados, n = por_electrodo(crece), int((np.asarray(marca) > 0).sum()), len(canales)
    tope = _tope(crece.to_numpy())
    with plt.rc_context(ESTILO_TIMES):
        fig, (hace, marco, mira) = plt.subplots(1, 3, figsize=(13.5, 5.9))
        fig.subplots_adjust(left=0.02, right=0.98, top=0.76, bottom=0.10, wspace=0.08)
        # 1) Lo que hace la crisis
        dibujar_mapa_cabeza(hace, colores.to_dict(), MAPA_COLOR, vmin=EL_DOBLE_DB, vmax=tope, marcar_maximo=False)
        for e in colores.index:
            x, y = POSICIONES_1020[e]
            hace.text(x, y + 0.04, e, ha='center', va='bottom', fontsize=9, zorder=4)
        _barra(fig, hace, tope, orientation='horizontal', fraction=0.04, pad=0.02, shrink=0.7)
        # 2) Dónde la marcó el anotador y 3) dónde mira el modelo
        dibujar_lineas(marco, marca, canales, FUCSIA)
        dibujar_lineas(mira, peso, canales, ROJO)
        # 4) Los textos
        for eje, texto, color in ((hace, f'1 · Qué HACE la crisis (ritmo {ritmo})', NEGRO), (marco, '2 · Dónde la MARCÓ el anotador', FUCSIA), (mira, f'3 · Dónde MIRA {modelo}', ROJO)):
            eje.set_title(texto, fontsize=14, fontweight='bold', color=color)
        pie = f'los {n} canales marcados: toda la cabeza' if marcados == n else f'{marcados} de {n} canales marcados'
        marco.text(0.5, -0.03, pie, ha='center', va='top', fontsize=11, transform=marco.transAxes)
        mira.text(0.5, -0.03, f'más grueso = pesa más · gris: hacia {en_contra}', ha='center', va='top', fontsize=11, transform=mira.transAxes)
        cabecera(fig, titulo, subtitulo)
    return fig


def dibujar_ritmos(ritmos, nota, crisis, clip, titulo, subtitulo):
    """ritmos: (segundos x ritmos) en dB. crisis y clip: (desde, hasta).
    nota: tabla con segundo, nota (0-1) y suena, o None si el modelo no pone una nota a cada momento (entonces solo salen los ritmos)."""
    with plt.rc_context(ESTILO_TIMES):
        alturas = [1.7] if nota is None else [1, 1.7]
        fig, ejes = plt.subplots(len(alturas), 1, figsize=(13, 2 + 1.7 * sum(alturas)), height_ratios=alturas, sharex=True, squeeze=False)
        *arriba, abajo = ejes[:, 0]
        fig.subplots_adjust(left=0.07, right=0.87, top=1 - 1.05 / fig.get_size_inches()[1], bottom=0.6 / fig.get_size_inches()[1], hspace=0.12)
        for eje in ejes[:, 0]:
            eje.axvspan(*crisis, color=ROJO, alpha=0.10, lw=0)
            eje.axvspan(*clip, facecolor='none', edgecolor=NEGRO, ls='--', lw=1.2)
            eje.spines[['top', 'right']].set_visible(False)
        # 1) La nota del modelo, si la hay
        for eje in arriba:
            # cada nota vale hasta la siguiente: así se ve también un aviso que dura un solo instante
            hasta = np.append(nota.segundo.to_numpy(float)[1:], ritmos.index.max())
            suena = nota.suena.to_numpy(bool)
            eje.bar(nota.segundo[suena], 1, width=(hasta - nota.segundo.to_numpy(float))[suena], align='edge', color=ROJO, alpha=0.45, lw=0, label='suenan bastantes\ndetectores')
            eje.step(nota.segundo, nota.nota, where='post', color=NEGRO, lw=1.8, label='nota del detector')
            eje.set(ylim=(0, 1.02), ylabel='nota (0-1)')
            eje.legend(frameon=False, fontsize=10, loc='upper left', bbox_to_anchor=(1.005, 1.02))
        # 2) Los ritmos
        for banda in ritmos:
            abajo.plot(ritmos.index, ritmos[banda], color=COLORES_BANDA[banda], lw=2, label=banda)
        abajo.axhline(0, color=GRIS, lw=0.8)
        abajo.set(xlabel='segundo del fichero', ylabel='cuánto crece (dB)', xlim=(ritmos.index.min(), ritmos.index.max()))
        abajo.legend(frameon=False, fontsize=11, loc='upper left', bbox_to_anchor=(1.005, 1.02), title='ritmo')
        cabecera(fig, titulo, subtitulo)
    return fig


def dibujar_cerebros(crisis, titulo, subtitulo):
    """crisis: lista de {'nombre', 'capturas' {vista: imagen}, 'limites' (cerebro.limites_color), 'region'}. Una fila por crisis."""
    vistas, n = list(crisis[0]['capturas']), len(crisis)
    with plt.rc_context(ESTILO_TIMES):
        alto = 3.3 * n + 1.1
        fig, ejes = plt.subplots(n, len(vistas), figsize=(4.0 * len(vistas) + 1.0, alto), squeeze=False)
        fig.subplots_adjust(left=0.02, right=0.98, top=1 - 1.45 / alto, bottom=0.3 / alto, hspace=0.30, wspace=0.03)
        for fila, c in zip(ejes, crisis):
            for eje, vista in zip(fila, vistas):
                eje.imshow(c['capturas'][vista])
                eje.axis('off')
                if fila is ejes[0]:
                    eje.text(0.5, 1.22, f'desde {"la " if vista in ("izquierda", "derecha") else ""}{vista}', ha='center', fontsize=12, color=GRIS, transform=eje.transAxes)
            fila[0].text(0, 1.05, c['nombre'], fontsize=14, fontweight='bold', color=NEGRO, transform=fila[0].transAxes)
            fila[1].text(0.5, 1.05, c['region'], fontsize=12, color=ROJO, transform=fila[1].transAxes)
            limites = Normalize(c['limites']['fmin'], c['limites']['fmax'])
            fig.colorbar(ScalarMappable(limites, cmap=MAPA_COLOR), ax=fila.tolist(), fraction=0.015, pad=0.01, extend='min').set_label('cuánto crece (dB)')
        cabecera(fig, titulo, subtitulo)
    return fig
