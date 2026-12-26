"""
La figura de una ejecución: el EEG entero con los avisos, las crisis y su tipo, y un trozo ampliado.

Motivo para cambiar: que cambie cómo se dibuja lo que contesta el sistema. Solo dibuja: todo llega ya calculado.

De arriba abajo (solo sale lo que está encendido):
    qué dice el sistema     barras: avisos, crisis detectadas y marcas del neurólogo. El color de una crisis es lo que contesta el clasificador
    el EEG entero           los 16 canales, de principio a fin del fichero
    la nota de predicción   una por minuto, con su listón
    los votos del detector  de 0 a 5, cada 2 s
    30 segundos ampliados   regla fija: la primera crisis; si no hay, el primer aviso; si no, el principio
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MultipleLocator

from tfm_comun.senal.remuestreo import FS_OBJETIVO
from tfm_comun.sistema.guardar import hora
from tfm_comun.sistema.lectura import CANALES
from tfm_comun.visual.colores import BORDES_CLASE, COLOR_DESTACADO, COLORES_CLASE, COLORES_ESQUEMA, COLORES_ETIQUETA
from tfm_comun.visual.comparar_adaptador import centrar
from tfm_comun.visual.tipografia import ESTILO_TIMES

NEGRO, ROJO, GRIS = COLORES_ESQUEMA['negro'], COLORES_ESQUEMA['rojo'], COLORES_ESQUEMA['gris']
COLOR_TIPO = {'CF': COLORES_ETIQUETA['fnsz'], 'GN': COLORES_ETIQUETA['gnsz'], 'AB': COLORES_ETIQUETA['absz'], 'dudoso': COLOR_DESTACADO}
SIN_TIPO = COLORES_CLASE['ictal']
AMPLIADO_S, ANTES_S, COLUMNAS, POR_CADENA = 30, 6, 2400, 4


def trozo_ampliado(r):
    """(desde_s, hasta_s, por qué ese trozo): siempre con la misma regla, para no elegir el más bonito."""
    ev, dura = r.eventos, r.entrada.duracion_s
    crisis = ev[ev.evento != 'aviso de crisis']
    if len(crisis):
        c = crisis.iloc[0]
        desde, porque = c.inicio_s - ANTES_S, f'la primera {c.evento}'
    elif len(ev):
        desde, porque = ev.aviso_s.iloc[0] - AMPLIADO_S, 'justo antes del primer aviso'
    else:
        desde, porque = 0.0, 'el principio del fichero'
    desde = max(0.0, min(float(desde), dura - AMPLIADO_S))
    return desde, min(dura, desde + AMPLIADO_S), porque


def _canales(eje, senal, desde_s, separacion, faltan, entero):
    """Los 16 canales, uno debajo de otro. entero: se dibuja el recorrido (del punto más bajo al más alto) de cada columna."""
    n = senal.shape[1]
    if entero and n > 2 * COLUMNAS:
        cortes = np.linspace(0, n, COLUMNAS + 1).astype(int)[:-1]
        bajo, alto = np.minimum.reduceat(senal, cortes, axis=1), np.maximum.reduceat(senal, cortes, axis=1)
        tiempo = desde_s + cortes / FS_OBJETIVO
    for i, canal in enumerate(CANALES):
        y = -i * separacion
        if canal in faltan:
            eje.axhline(y, color=ROJO, lw=1, ls='--')
            eje.text(0.5, y, 'falta este canal', color=ROJO, ha='center', va='center', backgroundcolor='white', fontsize=9, transform=eje.get_yaxis_transform())
        elif entero and n > 2 * COLUMNAS:
            limite = 0.95 * separacion
            eje.fill_between(tiempo, y + np.clip(bajo[i], -limite, limite), y + np.clip(alto[i], -limite, limite), color=NEGRO, lw=0.2)
        else:
            eje.plot(desde_s + np.arange(n) / FS_OBJETIVO, y + senal[i], color=NEGRO, lw=0.6)
    for k in range(POR_CADENA, len(CANALES), POR_CADENA):
        eje.axhline(-(k - 0.5) * separacion, color=ROJO, lw=0.5, alpha=0.5)
    eje.set_yticks(-np.arange(len(CANALES)) * separacion, CANALES, fontsize=8)
    eje.set_ylim(-(len(CANALES) - 0.2) * separacion, 0.9 * separacion)


def _barras(eje, r):
    """La franja de arriba: una fila por cada cosa que se ha señalado."""
    ev, filas = r.eventos, []
    if r.interruptores['prediccion']:
        filas.append(('avisos: "se espera una crisis aquí"', ev[ev.evento == 'aviso de crisis'], lambda f: COLORES_CLASE['preictal'], r.frases['prediccion']))
    if r.interruptores['deteccion']:
        filas.append(('crisis detectadas', ev[ev.evento == 'crisis detectada'], lambda f: COLOR_TIPO.get(f.respuesta_tipo, SIN_TIPO), r.frases['deteccion']))
    marcadas = ev[ev.evento == 'crisis marcada por el neurólogo']
    if len(marcadas):
        filas.append(('marcas del neurólogo, con el tipo del modelo', marcadas, lambda f: COLOR_TIPO.get(f.respuesta_tipo, SIN_TIPO), ''))
    elif r.entrada.marcas is not None:
        filas.append(('marcas del neurólogo', r.entrada.marcas, lambda f: GRIS, ''))
    minimo = r.entrada.duracion_s / 500                                             # para que una crisis de 5 s se vea en un fichero de una hora
    for i, (_, tabla, color, respuesta) in enumerate(filas):
        for f in tabla.itertuples():
            eje.barh(-i, max(f.fin_s - f.inicio_s, minimo), left=f.inicio_s, height=0.62, color=color(f), edgecolor=NEGRO, lw=0.4)
            if getattr(f, 'evento', '') == 'aviso de crisis':
                eje.plot(f.aviso_s, -i, marker='v', color=BORDES_CLASE['preictal'], ms=9, zorder=5)
        if not len(tabla):
            eje.text(0.5, -i, respuesta if respuesta.startswith(('sin ', 'no contesta')) else 'ninguna', color=GRIS, ha='center', va='center', transform=eje.get_yaxis_transform())
    if not filas:
        eje.text(0.5, 0, 'todo apagado: solo se ve la señal', color=GRIS, ha='center', va='center', transform=eje.transAxes)
    eje.set_yticks([-i for i in range(len(filas))], [f[0] for f in filas], fontsize=9)
    eje.set_ylim(-max(len(filas), 1) + 0.4, 0.6)
    frases = {f.respuesta_tipo: f.frase_tipo for f in ev.itertuples()}
    leyenda = [Patch(facecolor=color, edgecolor=NEGRO, label=frases[t]) for t, color in COLOR_TIPO.items() if t in frases]
    if (~ev[ev.evento != 'aviso de crisis'].respuesta_tipo.isin(list(COLOR_TIPO))).any():
        leyenda.append(Patch(facecolor=SIN_TIPO, edgecolor=NEGRO, label='crisis, sin tipo'))
    if (ev.evento == 'aviso de crisis').any():
        leyenda.append(plt.Line2D([], [], marker='v', color=BORDES_CLASE['preictal'], ls='', label='cuándo suena el aviso'))
    if leyenda:
        eje.legend(handles=leyenda, frameon=False, fontsize=9, loc='upper left', bbox_to_anchor=(1.0, 1.05))


def _marcas_de_tiempo(eje, segundos):
    """Marcas en números redondos (cada 5 s, 1 min, 10 min...), como mucho 10."""
    paso = next((p for p in (5, 10, 30, 60, 120, 300, 600, 900, 1800, 3600) if segundos / p <= 10), 7200)
    eje.xaxis.set_major_locator(MultipleLocator(paso))
    eje.xaxis.set_major_formatter(FuncFormatter(lambda x, _: hora(max(x, 0))))


def _sombrear(eje, r):
    for c in r.eventos[r.eventos.evento != 'aviso de crisis'].itertuples():
        eje.axvspan(c.inicio_s, c.fin_s, color=COLOR_TIPO.get(c.respuesta_tipo, SIN_TIPO), alpha=0.18, lw=0)


def figura(r):
    """La figura de un Resultado. Necesita r.senal (los 16 canales limpios del EDF entero)."""
    dura, v = r.entrada.duracion_s, r.ventanas
    paneles = [('barras', 1.3), ('entero', 6.0)] + [(p, 1.5) for p in ('prediccion', 'deteccion') if (v.pieza == p).any()] + [('ampliado', 5.2)]
    senal = centrar(np.asarray(r.senal, np.float32))
    vivos = [i for i, c in enumerate(CANALES) if c not in r.entrada.faltan]
    separacion = max(20.0, 2.5 * float(np.median(np.percentile(np.abs(senal[vivos][:, ::50]), 95, axis=1))) if vivos else 100.0)

    with plt.rc_context(ESTILO_TIMES):
        fig, ejes = plt.subplots(len(paneles), 1, figsize=(15, sum(alto for _, alto in paneles) + 1.2), height_ratios=[alto for _, alto in paneles], layout='constrained')
        for eje, (panel, _) in zip(ejes, paneles):
            if panel == 'barras':
                _barras(eje, r)
                eje.set_title('Qué dice el sistema', loc='left', fontsize=11, fontweight='bold', color=ROJO)
            elif panel == 'entero':
                _canales(eje, senal, 0.0, separacion, r.entrada.faltan, entero=True)
                _sombrear(eje, r)
                eje.set_title(f'El EEG entero ({separacion:.0f} µV entre canales)', loc='left', fontsize=11, fontweight='bold')
            elif panel == 'prediccion':
                t = v[v.pieza == 'prediccion']
                eje.step(t.hasta_s, t.nota.astype(float), where='pre', color=BORDES_CLASE['preictal'], lw=1.2)
                eje.axhline(r.modelos['prediccion']['liston'], color=GRIS, ls=':')
                eje.set(ylim=(-0.05, 1.05), ylabel='nota (0-1)')
                eje.set_title(f'Predicción: la nota de cada minuto. El aviso suena al llegar a {str(r.modelos["prediccion"]["liston"]).replace(".", ",")}', loc='left', fontsize=11)
            elif panel == 'deteccion':
                t = v[v.pieza == 'deteccion']
                eje.step(t.hasta_s, t.votos.astype(float), where='post', color=NEGRO, lw=1)
                eje.axhline(r.modelos['deteccion']['votos necesarios'], color=GRIS, ls=':')
                eje.set(ylim=(-0.3, 5.4), yticks=range(6), ylabel='votos')
                eje.set_title(f'Detección: cuántos de los 5 detectores ven una crisis (hacen falta {r.modelos["deteccion"]["votos necesarios"]})', loc='left', fontsize=11)
            else:
                desde, hasta, porque = trozo_ampliado(r)
                a, b = int(desde * FS_OBJETIVO), int(hasta * FS_OBJETIVO)
                trozo = centrar(senal[:, a:b])
                sep = max(20.0, 2.5 * float(np.median(np.percentile(np.abs(trozo[vivos]), 95, axis=1))) if vivos else 100.0)
                _canales(eje, trozo, desde, sep, r.entrada.faltan, entero=False)
                _sombrear(eje, r)
                eje.set_title(f'{hasta - desde:.0f} segundos ampliados: {porque} ({sep:.0f} µV entre canales)', loc='left', fontsize=11, fontweight='bold')
                eje.set_xlim(desde, hasta)
                eje.set_xlabel('hora dentro del fichero (h:mm:ss)')
            if panel != 'ampliado':
                eje.set_xlim(0, dura)
            _marcas_de_tiempo(eje, np.ptp(eje.get_xlim()))
            eje.spines[['top', 'right']].set_visible(False)
        fig.suptitle(f'{r.entrada.fichero} · {hora(dura)} de EEG · no es un producto médico', x=0.01, ha='left', fontsize=14, fontweight='bold')
    return fig
