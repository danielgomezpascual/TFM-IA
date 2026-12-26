"""Las figuras propias de la clasificación (F06.02.TUSZ). Las demás son las de toda la Fase 6 (ficha.py).

Motivo para cambiar: que cambie cómo se enseña por qué el clasificador dice un tipo.

    dibujar_votos()   -> qué dice cada parte del clasificador y qué medidas empujan más, en una crisis.
    dibujar_calma()   -> qué contesta con la crisis delante y qué contesta con solo calma, paciente a paciente.
"""

import matplotlib.pyplot as plt
import numpy as np

from tfm_comun.explicabilidad.figuras_crisis import cabecera
from tfm_comun.visual.colores import COLORES_ESQUEMA
from tfm_comun.visual.numeros import decimal
from tfm_comun.visual.tipografia import ESTILO_TIMES

NEGRO, ROJO, GRIS = COLORES_ESQUEMA['negro'], COLORES_ESQUEMA['rojo'], COLORES_ESQUEMA['gris']


def _figura(titulo, subtitulo, ancho, alto, anchos):
    fig, ejes = plt.subplots(1, len(anchos), figsize=(ancho, alto), width_ratios=anchos, layout='constrained', squeeze=False)
    fig.get_layout_engine().set(rect=(0, 0, 1, 1 - 0.95 / alto))
    cabecera(fig, titulo, subtitulo)
    for eje in ejes[0]:
        eje.spines[['top', 'right']].set_visible(False)
    return fig, ejes[0]


def dibujar_votos(votos, empuja, hacia, titulo, subtitulo):
    """votos: tabla (parte x tipo) en %, con NaN donde esa parte no opina. empuja: Series grupo -> puntos. hacia: (en contra, a favor)."""
    with plt.rc_context(ESTILO_TIMES):
        fig, (izq, der) = _figura(titulo, subtitulo, 13, 5.6, [1, 1.05])
        # 1) Qué dice cada parte
        alto = 0.8 / votos.shape[1]
        for j, (tipo, color) in enumerate(zip(votos.columns, (NEGRO, GRIS, ROJO))):
            y, v = np.arange(len(votos)) + (j - (votos.shape[1] - 1) / 2) * alto, votos[tipo].to_numpy(float)
            izq.barh(y, np.nan_to_num(v), height=alto * 0.9, color=color, label=tipo)
            for a, b in zip(y, v):
                if np.isfinite(b):
                    izq.text(b + 1, a, f'{decimal(b, 0)} %', va='center', fontsize=9)
        izq.set(yticks=range(len(votos)), yticklabels=votos.index, xlim=(0, 118), xticks=range(0, 101, 25), xlabel='% que da a cada tipo')
        izq.invert_yaxis()
        izq.set_title('Qué dice cada parte', fontsize=12)
        fig.legend(*izq.get_legend_handles_labels(), loc='outside lower left', ncols=3, frameon=False)
        # 2) Qué medidas empujan más
        e = empuja.reindex(empuja.abs().sort_values(ascending=False).index).head(8)[::-1]
        der.barh(range(len(e)), e, color=[ROJO if v > 0 else GRIS for v in e])
        der.axvline(0, color=NEGRO, lw=0.8)
        der.set(yticks=range(len(e)), yticklabels=e.index, xlabel=f'puntos: hacia {hacia[0]}  ←   →  hacia {hacia[1]}')
        der.set_title('Qué medidas empujan más (SHAP)', fontsize=12)
    return fig


def dibujar_calma(tabla, titulo, subtitulo):
    """tabla: una fila por paciente con es ('focal' o 'generalizada'), crisis y calma (puntos hacia generalizada)."""
    with plt.rc_context(ESTILO_TIMES):
        t = tabla.sort_values(['es', 'calma']).reset_index(drop=True)
        fig, (eje,) = _figura(titulo, subtitulo, 11, 0.27 * len(t) + 2.4, [1])
        for i, f in t.iterrows():
            color = ROJO if f.es == 'generalizada' else NEGRO
            eje.plot([f.calma, f.crisis], [i, i], color=GRIS, lw=1, zorder=1)
            eje.scatter(f.calma, i, s=46, facecolor='white', edgecolor=color, lw=1.6, zorder=2)
            eje.scatter(f.crisis, i, s=46, color=color, zorder=3)
        eje.axvline(0, color=NEGRO, lw=0.9, ls='--')
        eje.set(yticks=range(len(t)), yticklabels=t.patient, ylim=(-0.7, len(t) - 0.3), xlabel='puntos: dice focal  ←   →  dice generalizada')
        for texto, es in zip(eje.get_yticklabels(), t.es):
            texto.set_color(ROJO if es == 'generalizada' else NEGRO)
        marca = lambda c, lleno: plt.Line2D([], [], ls='', marker='o', ms=7, mec=c, mfc=c if lleno else 'white', mew=1.6)
        fig.legend([marca(NEGRO, True), marca(NEGRO, False), marca(ROJO, True), marca(ROJO, False)],
                   ['focal: con la crisis', 'focal: solo calma', 'generalizada: con la crisis', 'generalizada: solo calma'], loc='outside lower center', ncols=4, frameon=False)
    return fig
