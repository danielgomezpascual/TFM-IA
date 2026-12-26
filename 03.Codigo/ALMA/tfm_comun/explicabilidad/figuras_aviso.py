"""Las figuras propias de la predicción (F06.03.CHB). Las demás son las de toda la Fase 6.

Motivo para cambiar: que cambie cómo se enseña por qué avisa el modelo.

    dibujar_nota()          -> la nota minuto a minuto, el aviso y cuándo llega la crisis.
    dibujar_cabezas_aviso() -> qué cambia en ese minuto, dónde mira el modelo y dónde empieza la crisis que llegó después.
    dibujar_ritmos_aviso()  -> cómo cambian los ritmos y cuánto pone cada uno en la nota (SHAP).
"""

import matplotlib.pyplot as plt
import numpy as np

from tfm_comun.explicabilidad.figuras_crisis import cabecera, dibujar_lineas
from tfm_comun.explicabilidad.figuras_deteccion import MAPA_ROJO
from tfm_comun.explicabilidad.propagacion import EL_DOBLE_DB, encendidos, por_electrodo
from tfm_comun.visual.cabeza import POSICIONES_1020
from tfm_comun.visual.cerebro import MAPA_COLOR
from tfm_comun.visual.colores import COLORES_BANDA, COLORES_ESQUEMA
from tfm_comun.visual.mapa_cabeza import dibujar_mapa_cabeza
from tfm_comun.visual.tipografia import ESTILO_TIMES

NEGRO, ROJO, GRIS = COLORES_ESQUEMA['negro'], COLORES_ESQUEMA['rojo'], COLORES_ESQUEMA['gris']


def _con_huecos(x, y, hueco=1.6):
    """Corta la línea donde no hay grabación, para no unir dos ratos separados."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    corte = np.flatnonzero(np.diff(x) > hueco) + 1
    return np.insert(x, corte, np.nan), np.insert(y, corte, np.nan)


def _fondo(eje, ventana, minuto):
    if ventana:
        eje.axvspan(*ventana, color=ROJO, alpha=0.10, lw=0)
        eje.axvline(0, color=ROJO, lw=2)
    eje.axvspan(minuto - 1, minuto, facecolor='none', edgecolor=NEGRO, ls='--', lw=1.2)
    eje.spines[['top', 'right']].set_visible(False)


def dibujar_nota(linea, liston, minuto, ventana, titulo, subtitulo, eje_x):
    """linea: tabla con x (minutos) y nota. minuto: cuándo acaba el minuto explicado. ventana: (desde, hasta), donde un aviso es bueno, o None."""
    with plt.rc_context(ESTILO_TIMES):
        fig, eje = plt.subplots(figsize=(13, 4.4))
        fig.subplots_adjust(left=0.06, right=0.98, top=0.76, bottom=0.14)
        _fondo(eje, ventana, minuto)
        eje.plot(*_con_huecos(linea.x, linea.nota), color=NEGRO, lw=1.6)
        eje.axhline(liston, color=ROJO, ls=':', lw=1.5)
        eje.text(linea.x.min(), liston + 0.02, ' el listón', color=ROJO, va='bottom', fontsize=11)
        if ventana:
            eje.text(0, 1.03, 'la crisis ', color=ROJO, ha='right', fontweight='bold')
            eje.text(np.mean(ventana), 1.03, 'aquí el aviso es bueno', color=ROJO, ha='center', fontsize=11)
        eje.set(ylim=(0, 1.0), ylabel='nota (0-1)', xlabel=eje_x, xlim=(linea.x.min(), max(linea.x.max(), 0.5) if ventana else linea.x.max()))
        cabecera(fig, titulo, subtitulo)
    return fig


def dibujar_cabezas_aviso(cambia, ritmo, peso, canales, empieza, ritmo_crisis, titulo, subtitulo):
    """cambia: {canal: dB} en el minuto explicado. peso: un número por canal. empieza: {canal: dB} al empezar la crisis, o None (falsa alarma)."""
    n, tope = 2 if empieza is None else 3, max(3.0, float(np.nanmax(np.abs(cambia))))
    with plt.rc_context(ESTILO_TIMES):
        fig, ejes = plt.subplots(1, n, figsize=(4.5 * n, 5.9))
        fig.subplots_adjust(left=0.02, right=0.98, top=0.76, bottom=0.10, wspace=0.08)
        colores = por_electrodo(cambia)
        dibujar_mapa_cabeza(ejes[0], colores.to_dict(), MAPA_ROJO, vmin=-tope, vmax=tope, marcar_maximo=False)
        for e in colores.index:
            x, y = POSICIONES_1020[e]
            ejes[0].text(x, y + 0.04, e, ha='center', va='bottom', fontsize=9, zorder=4)
        ejes[0].set_title(f'1 · Qué CAMBIA en ese minuto ({ritmo})', fontsize=14, fontweight='bold', color=NEGRO)
        fig.colorbar(plt.cm.ScalarMappable(plt.Normalize(-tope, tope), MAPA_ROJO), ax=ejes[0], orientation='horizontal', fraction=0.04, pad=0.02, shrink=0.7).set_label('baja  ←  frente a la calma (dB)  →  sube')
        dibujar_lineas(ejes[1], peso, canales, ROJO)
        ejes[1].set_title('2 · Dónde MIRA el modelo', fontsize=14, fontweight='bold', color=ROJO)
        ejes[1].text(0.5, -0.03, 'más grueso = pesa más · gris: hacia calma', ha='center', va='top', fontsize=11, transform=ejes[1].transAxes)
        if empieza is not None:
            sube = max(6.0, float(np.nanmax(empieza)))
            dibujar_mapa_cabeza(ejes[2], por_electrodo(empieza).to_dict(), MAPA_COLOR, vmin=EL_DOBLE_DB, vmax=sube, marcar_maximo=False)
            ejes[2].set_title(f'3 · Dónde EMPIEZA la crisis ({ritmo_crisis})', fontsize=14, fontweight='bold', color=NEGRO)
            cuantos, hay = encendidos(empieza)
            fig.colorbar(plt.cm.ScalarMappable(plt.Normalize(EL_DOBLE_DB, sube), MAPA_COLOR), ax=ejes[2], orientation='horizontal', fraction=0.04, pad=0.02, shrink=0.7,
                         extend='min').set_label(f'cuánto crece (dB) · {cuantos} de {hay} canales al doble o más')
        cabecera(fig, titulo, subtitulo)
    return fig


def dibujar_ritmos_aviso(linea, shap, minuto, ventana, titulo, subtitulo, eje_x):
    """linea: tabla con x (minutos) y una columna por ritmo, en dB. shap: Series ritmo -> puntos."""
    with plt.rc_context(ESTILO_TIMES):
        fig, (izq, der) = plt.subplots(1, 2, figsize=(14, 4.9), width_ratios=[2.6, 1])
        fig.subplots_adjust(left=0.055, right=0.98, top=0.74, bottom=0.13, wspace=0.16)
        _fondo(izq, ventana, minuto)
        for r in shap.index:
            suave = linea[r].rolling(5, min_periods=1).median()                       # la mediana de 5 min: un movimiento suelto no manda
            izq.plot(*_con_huecos(linea.x, suave), color=COLORES_BANDA[r], lw=1.8, label=r)
        izq.axhline(0, color=GRIS, lw=0.8)
        izq.set(xlabel=eje_x, ylabel='frente a la calma (dB)', xlim=(linea.x.min(), max(linea.x.max(), 0.5) if ventana else linea.x.max()))
        izq.set_title('Cómo cambia cada ritmo (mediana de 5 minutos)', fontsize=12, pad=22)
        izq.legend(frameon=False, ncols=5, loc='lower center', bbox_to_anchor=(0.5, 0.985), fontsize=10)
        der.barh(range(len(shap)), shap, color=[ROJO if v > 0 else GRIS for v in shap])
        der.axvline(0, color=NEGRO, lw=0.8)
        der.set(yticks=range(len(shap)), yticklabels=shap.index, xlabel='puntos: hacia calma  ←   →  hacia aviso')
        der.invert_yaxis()
        der.set_title('Cuánto pone cada uno en la nota (SHAP)', fontsize=12)
        der.spines[['top', 'right']].set_visible(False)
        cabecera(fig, titulo, subtitulo)
    return fig
