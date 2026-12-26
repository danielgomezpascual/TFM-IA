"""¿De dónde sale una mejora? Partir la diferencia con el sistema en trozos, para ver si es real o suerte (F05.23.TUSZ, F05.24.TUSZ).

Motivo para cambiar: que cambie cómo se mira si una mejora depende de pocos pacientes, de un pliegue, de una semilla o de la duración.

Una mejora real debería salir en casi todos los pliegues (y semillas, si hay redes), aguantar al quitar a los pacientes que
más aportan y tener sentido según la duración de la crisis. Si solo sale en un trozo, puede ser azar o cosa de pocas personas.
"""

import numpy as np
import pandas as pd

from tfm_comun.clasificacion.focal_generalizada import media_f1
from tfm_comun.clasificacion.juzgar_mejora import diferencia

DURACIONES = {'hasta 12 s': (0, 12), '12-60 s': (12, 60), 'más de 60 s': (60, np.inf)}


def _cambio(nuevo, antes, filas):
    return media_f1(nuevo[filas]) - media_f1(antes[filas])


def de_donde_sale(nuevo, antes, clips_inicio, por_semilla=None, nivel=0.95):
    """La diferencia (nuevo - sistema) en la media F1 CF-GN, con el clip del inicio, partida en trozos.

    Parámetros:
        nuevo, antes: notas del inicio, en el orden de clips_inicio (con pliegue, split y duracion_s).
        por_semilla: {semilla: notas del inicio con esa semilla sola}, si el modelo nuevo lleva redes; si no, None.
    Devuelve (tabla, los 3 pacientes que más aportan). Tabla: grupo, parte, diferencia, desde, hasta, crisis, pacientes.
    """
    nuevo, antes, clips_inicio = (x.reset_index(drop=True) for x in (nuevo, antes, clips_inicio))
    filas = [('total', 'todas', *diferencia(nuevo, antes, nivel), len(nuevo), nuevo.patient.nunique())]

    def parte(grupo, nombre, s):
        if s.sum() and nuevo[s].clase_tang.isin(['CF', 'GN']).any():
            filas.append((grupo, nombre, *diferencia(nuevo[s], antes[s], nivel), int(s.sum()), nuevo[s].patient.nunique()))
    for k in sorted(clips_inicio.pliegue.unique()):
        parte('pliegue', str(k), (clips_inicio.pliegue == k).to_numpy())
    for nombre in ('train', 'dev'):
        parte('partición', nombre, (clips_inicio.split == nombre).to_numpy())
    for nombre, (a, b) in DURACIONES.items():
        parte('duración de la crisis', nombre, clips_inicio.duracion_s.between(a, b, inclusive='left').to_numpy())
    for semilla, n in (por_semilla or {}).items():
        filas.append(('semilla', str(semilla), *diferencia(n.reset_index(drop=True), antes, nivel), len(n), n.patient.nunique()))

    # Pacientes: quitar uno a uno y ver con cuál se va más mejora; luego quitar los 3 que más aportan, juntos
    sin = {p: _cambio(nuevo, antes, (nuevo.patient != p).to_numpy()) for p in sorted(nuevo.patient.unique())}
    mas_aportan = sorted(sin, key=lambda p: sin[p])[:3]
    filas.append(('pacientes', f'sin {mas_aportan[0]} (el que más aporta)', sin[mas_aportan[0]], np.nan, np.nan, int((nuevo.patient != mas_aportan[0]).sum()), nuevo.patient.nunique() - 1))
    s = ~nuevo.patient.isin(mas_aportan).to_numpy()
    filas.append(('pacientes', 'sin los 3 que más aportan', _cambio(nuevo, antes, s), np.nan, np.nan, int(s.sum()), nuevo.patient.nunique() - 3))
    tabla = pd.DataFrame(filas, columns=['grupo', 'parte', 'diferencia', 'desde', 'hasta', 'crisis', 'pacientes'])
    assert abs(tabla.diferencia.iloc[0] - _cambio(nuevo, antes, np.ones(len(nuevo), bool))) < 1e-9
    return tabla, mas_aportan


def figura(tabla, titulo, mejora_minima, colores, ax):
    """Un punto por trozo con su intervalo; el total en rojo. Línea gris en 0 y roja discontinua en lo que pide la regla."""
    t = tabla.iloc[::-1].reset_index(drop=True)
    for i, f in t.iterrows():
        color = colores['rojo'] if f.grupo == 'total' else colores['negro']
        if np.isfinite(f.desde):
            ax.plot([f.desde, f.hasta], [i, i], color=color, lw=1.5)
        ax.plot(f.diferencia, i, 'o', color=color, ms=5)
    ax.axvline(0, color='gray', lw=0.8)
    ax.axvline(mejora_minima, color=colores['rojo'], lw=0.8, ls='--')
    ax.text(mejora_minima, len(t) - 0.4, ' lo que pide la regla', color=colores['rojo'], fontsize=9, va='bottom')
    ax.set_yticks(range(len(t)), [f'{g}: {p}' if g != 'total' else 'TOTAL' for g, p in zip(t.grupo, t.parte)])
    ax.set(xlabel='diferencia en la media F1 CF-GN frente al sistema (más = mejor)', ylim=(-0.7, len(t) + 0.3), title=titulo)
    ax.spines[['top', 'right']].set_visible(False)
