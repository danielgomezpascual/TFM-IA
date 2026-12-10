"""Las cifras y la figura de "clasificar desde el detector" (F04.07 y F04.08.TUSZ).

Motivo para cambiar: que cambie cómo se comparan las tres versiones del clip o cómo se dibujan.

Tres preguntas, siempre con las MISMAS crisis en cada comparación (por parejas, sorteando pacientes):
    1. Todas las crisis: ¿cuánto se pierde con el clip del continuo (rejilla) frente al del neurólogo?
    2. Las crisis que el detector ve: neurólogo, rejilla y detector, sobre esas mismas crisis.
    3. De principio a fin (embudo): de cada clase, cuántas crisis se detectan y cuántas se detectan Y se clasifican bien.
       Una crisis que el detector no ve cuenta como fallo: en la demo, de esa crisis no sabríamos nada.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from tfm_comun.clasificacion.metricas import diferencia, intervalos, por_clase
from tfm_comun.clasificacion.parametros import NOMBRE_VERSION
from tfm_comun.visual.colores import COLORES_ESQUEMA
from tfm_comun.visual.numeros import decimal

CIFRAS_VERSIONES = ['F1 macro', 'exactitud equilibrada', 'F1 ponderada']
GRUPO_TODAS, GRUPO_DETECTADAS = 'todas las crisis', 'las que ve el detector'


def comparaciones(notas):
    """Qué se compara con qué: [(grupo, versión, notas)] con las crisis de cada grupo.

    notas: {version: notas de esa versión (una fila por crisis)}. Las del detector solo tienen las crisis que ve.
    """
    vistas = set(notas['detector'].crisis_id)
    salida = [(GRUPO_TODAS, v, notas[v]) for v in ('neurologo', 'rejilla')]
    salida += [(GRUPO_DETECTADAS, v, notas[v][notas[v].crisis_id.isin(vistas)]) for v in notas]
    return salida


def tabla_cifras(notas, veces, nivel, semilla):
    """Una fila por (grupo, versión): crisis, pacientes y cada cifra con su intervalo ('0,741 [0,646-0,817]')."""
    filas = {}
    for grupo, version, n in comparaciones(notas):
        t = intervalos(n, veces, nivel, semilla)
        fila = {'crisis': len(n), 'pacientes': n.patient.nunique()}
        for c in CIFRAS_VERSIONES:
            fila[c] = f'{decimal(t.loc[c, "valor"], 3)} [{decimal(t.loc[c, "desde"], 3)}-{decimal(t.loc[c, "hasta"], 3)}]'
            fila[f'{c} (valor)'] = float(t.loc[c, 'valor'])
        filas[(grupo, NOMBRE_VERSION[version])] = fila
    return pd.DataFrame(filas).T.rename_axis(['grupo de crisis', 'clip'])


def tabla_diferencias(notas, cifra, veces, nivel, semilla):
    """Diferencias por parejas en una cifra: rejilla - neurólogo (todas), detector - neurólogo y detector - rejilla (vistas).

    Veredicto: 🔴 baja si el intervalo queda entero por debajo de 0, 🟢 sube si queda entero por encima, ⚪ empate si no.
    """
    vistas = set(notas['detector'].crisis_id)
    def de(v, solo_vistas):
        n = notas[v]
        return n[n.crisis_id.isin(vistas)] if solo_vistas else n
    parejas = [(GRUPO_TODAS, 'rejilla', 'neurologo', False), (GRUPO_DETECTADAS, 'detector', 'neurologo', True),
               (GRUPO_DETECTADAS, 'detector', 'rejilla', True)]
    if 'detector_max' in notas:
        parejas += [(GRUPO_DETECTADAS, 'detector_max', 'neurologo', True), (GRUPO_DETECTADAS, 'detector_max', 'detector', True)]
    filas = []
    for grupo, a, b, solo in parejas:
        d, desde, hasta = diferencia(de(a, solo), de(b, solo), cifra, veces, nivel, semilla)
        filas.append({'grupo de crisis': grupo, 'comparación': f'{NOMBRE_VERSION[a]} − {NOMBRE_VERSION[b]}', 'diferencia': d,
                      'desde': desde, 'hasta': hasta,
                      'veredicto': '🔴 baja' if hasta < 0 else ('🟢 sube' if desde > 0 else '⚪ empate')})
    return pd.DataFrame(filas).set_index(['grupo de crisis', 'comparación'])


def tabla_por_clase(notas):
    """Sensibilidad de cada clase (parte de sus crisis que se clasifican bien) con cada versión, en las crisis que ve el
    detector. Columnas: crisis y una columna por versión."""
    vistas = set(notas['detector'].crisis_id)
    columnas = {NOMBRE_VERSION[v]: por_clase(n[n.crisis_id.isin(vistas)]).sensibilidad for v, n in notas.items()}
    tabla = pd.DataFrame(columnas)
    tabla.insert(0, 'crisis vistas', por_clase(notas['detector']).crisis)
    return tabla


def tabla_embudo(notas, version='detector'):
    """De principio a fin, por clase: crisis, detectadas y detectadas Y bien clasificadas (con el clip de `version`).

    notas: las de todas las versiones; 'neurologo' tiene todas las crisis (sirve de lista completa).
    """
    todas, det = notas['neurologo'], notas[version]
    clases = [c[5:] for c in todas.columns if c.startswith('prob_')]
    filas = {}
    for c in clases + ['todas']:
        t = todas if c == 'todas' else todas[todas.clase_tang == c]
        d = det if c == 'todas' else det[det.clase_tang == c]
        filas[c] = {'crisis': len(t), 'pacientes': t.patient.nunique(), 'detectadas': len(d),
                    'detectadas y bien clasificadas': int(d.acierto.sum()),
                    '% detectadas': 100 * len(d) / max(len(t), 1),
                    '% bien clasificadas de las detectadas': 100 * d.acierto.mean() if len(d) else np.nan,
                    '% de principio a fin': 100 * d.acierto.sum() / max(len(t), 1)}
    return pd.DataFrame(filas).T


def figura_versiones(por_clase_tabla, embudo, titulo, etiquetas_clase, titulo_embudo=None):
    """Dos paneles: (izq.) aciertos de cada clase con las tres versiones, en las crisis que ve el detector;
    (der.) el embudo de cada clase: no detectadas, detectadas pero mal clasificadas y detectadas y bien clasificadas."""
    clases = list(por_clase_tabla.index)
    versiones = [c for c in por_clase_tabla.columns if c != 'crisis vistas']
    colores = [COLORES_ESQUEMA['negro'], COLORES_ESQUEMA['gris'], COLORES_ESQUEMA['rojo'], '#e07a7c']
    fig, (a, b) = plt.subplots(1, 2, figsize=(13.5, 4.8), gridspec_kw={'width_ratios': [1.3, 1]})
    # 1) Aciertos por clase y versión
    ancho = 0.8 / len(versiones)
    x = np.arange(len(clases))
    for i, (v, color) in enumerate(zip(versiones, colores)):
        valores = 100 * por_clase_tabla[v].to_numpy(float)
        barras = a.bar(x + (i - (len(versiones) - 1) / 2) * ancho, valores, ancho, color=color, label=v)
        for barra, valor in zip(barras, valores):
            if np.isfinite(valor):
                a.text(barra.get_x() + barra.get_width() / 2, valor + 1.5, f'{valor:.0f}', ha='center', fontsize=7)
    a.set_xticks(x, [etiquetas_clase(c).replace(' · ', '\n') + f'\n({int(por_clase_tabla.loc[c, "crisis vistas"])} crisis vistas)'
                     for c in clases], fontsize=9)
    a.set_ylim(0, 110)
    a.set_ylabel('crisis bien clasificadas (%)')
    a.set_title(f'Mismas crisis, {len(versiones)} formas de elegir el clip')
    a.legend(frameon=False, fontsize=8, loc='lower center', bbox_to_anchor=(0.5, -0.42), ncol=2)
    a.spines[['top', 'right']].set_visible(False)
    # 2) Embudo por clase
    e = embudo.loc[clases]
    bien = e['detectadas y bien clasificadas'].to_numpy(float)
    mal = e['detectadas'].to_numpy(float) - bien
    no = e['crisis'].to_numpy(float) - e['detectadas'].to_numpy(float)
    total = np.maximum(e['crisis'].to_numpy(float), 1)
    y = np.arange(len(clases))[::-1]
    for valores, izquierda, color, nombre in [(bien, 0, COLORES_ESQUEMA['rojo'], 'detectada y bien clasificada'),
                                              (mal, bien, COLORES_ESQUEMA['gris'], 'detectada, mal clasificada'),
                                              (no, bien + mal, COLORES_ESQUEMA['fondo_gris'], 'el detector no la ve')]:
        b.barh(y, 100 * valores / total, left=100 * np.asarray(izquierda) / total, color=color, edgecolor=COLORES_ESQUEMA['gris'], linewidth=0.4, label=nombre)
    for yi, bi, t in zip(y, bien, total):
        b.text(1, yi, f'{100 * bi / t:.0f} %', va='center', color='white', fontsize=9, fontweight='bold')
    b.set_yticks(y, [f'{etiquetas_clase(c)}\n({int(t)} crisis)' for c, t in zip(clases, total)])
    b.set_xlim(0, 100)
    b.set_xlabel('parte de las crisis de la clase (%)')
    b.set_title(f'De principio a fin ({titulo_embudo}): detectar y acertar el tipo' if titulo_embudo
                else 'De principio a fin: detectar y además acertar el tipo')
    b.legend(frameon=False, fontsize=8, loc='lower center', bbox_to_anchor=(0.5, -0.38), ncol=3)
    b.spines[['top', 'right']].set_visible(False)
    fig.suptitle(titulo)
    fig.tight_layout()
    return fig
