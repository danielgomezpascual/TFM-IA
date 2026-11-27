"""
Pasar las funciones que el F01.03v de 🏥 TUSZ definía dentro del notebook a tfm_comun (para usarlas también en 🧒 CHB-MIT).

Motivo para cambiar: que se saquen más funciones de un notebook a tfm_comun (se añade un CAMBIO a la lista).

Qué hace
========
En fase_01/tusz/03v_visualizacion_crisis_tusz.ipynb:
    1. Quita las definiciones de rms (cuentas sueltas), dibujar_canales, espectro_medio, fondo_1f,
       frecuencia_caracteristica y potencia_por_canal.
    2. Añade sus imports desde tfm_comun:
           tfm_comun/senal/firma_crisis.py   -> rms_por_segundo, espectro_tramo, fondo_1f,
                                                frecuencia_caracteristica, potencia_por_canal
           tfm_comun/visual/trazado_eeg.py   -> dibujar_canales_apilados
    3. Cambia las llamadas: ahora las funciones reciben la señal como parámetro (antes la cogían del notebook).
           espectro_medio(a, b)              -> espectro_tramo(senal_uv, tiempos, FS, a, b)
           dibujar_canales(ax, a, b, sep...) -> dibujar_canales_apilados(ax, senal, tiempos, tcp.ch_names, a, b, sep,
                                                                         t_cero=t_crisis...)
           potencia_por_canal(a, b, f)       -> potencia_por_canal(senal_uv, tiempos, FS, tcp.ch_names, a, b, f)
    4. Quita esas funciones de los recuadros "📦 Variables de celdas anteriores" (ya no vienen de otra celda).
No cambia lo que calcula el notebook (mismas cuentas, mismo orden). No toca las salidas de las celdas.
Se puede ejecutar varias veces: lo que ya está cambiado se salta.

Uso (desde la carpeta ALMA, con el Python del proyecto)
=======================================================
    .venv\\Scripts\\python herramientas\\extraer_funciones_03v.py            -> SIMULACIÓN (no escribe nada)
    .venv\\Scripts\\python herramientas\\extraer_funciones_03v.py --aplicar  -> aplica los cambios
Antes de aplicar se guarda una copia: fase_01/tusz/03v_visualizacion_crisis_tusz.antes_de_extraer.ipynb
"""

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

RUTA_ALMA = Path(__file__).resolve().parents[1]
NOTEBOOK = RUTA_ALMA / 'fase_01' / 'tusz' / '03v_visualizacion_crisis_tusz.ipynb'
COPIA = NOTEBOOK.with_name('03v_visualizacion_crisis_tusz.antes_de_extraer.ipynb')

# (qué había, qué queda). Cada "qué había" tiene que estar UNA vez en el código del notebook.
# Las líneas sueltas van sin '\n' final: así se encuentran también si son la última línea de la celda.
CAMBIOS_CODIGO = [
    # 1) Imports nuevos, justo después del último import de tfm_comun de la sección 1
    ("from tfm_comun.visual.esquemas import dibujar_esquema_periodos\n",
     "from tfm_comun.visual.esquemas import dibujar_esquema_periodos\n"
     "from tfm_comun.senal.firma_crisis import (rms_por_segundo, espectro_tramo, fondo_1f, frecuencia_caracteristica,\n"
     "                                          potencia_por_canal)\n"
     "from tfm_comun.visual.trazado_eeg import dibujar_canales_apilados\n"),

    # 2) §9: RMS por segundo
    ("# RMS por segundo, media de los 22 canales\n"
     "muestras_1s = int(FS)\n"
     "n_seg = senal_uv.shape[1] // muestras_1s\n"
     "rms = np.sqrt((senal_uv[:, :n_seg * muestras_1s].reshape(len(tcp.ch_names), n_seg, muestras_1s) ** 2)\n"
     "              .mean(axis=2)).mean(axis=0)\n"
     "t_rms = np.arange(n_seg) + 0.5\n",
     "# RMS por segundo, media de los 22 canales (tfm_comun/senal/firma_crisis.py)\n"
     "t_rms, rms = rms_por_segundo(senal_uv, FS)\n"),

    # 3) §10: dibujar_canales pasa a tfm_comun/visual/trazado_eeg.py
    ("def dibujar_canales(ax, t_ini, t_fin, separacion_uv, canales=None, senal=None):\n"
     "    # Dibuja los canales TCP apilados entre t_ini y t_fin (s), con el tiempo relativo al inicio de la crisis.\n"
     "    # Como en los visores clínicos, cada canal se recorta a ±separación para que no pise a sus vecinos.\n"
     "    canales = canales or tcp.ch_names\n"
     "    senal = senal_uv if senal is None else senal\n"
     "    idx = [tcp.ch_names.index(c) for c in canales]\n"
     "    tramo_t = (tiempos >= t_ini) & (tiempos <= t_fin)\n"
     "    for fila, i in enumerate(idx):\n"
     "        recortada = np.clip(senal[i, tramo_t], -separacion_uv, separacion_uv)\n"
     "        ax.plot(tiempos[tramo_t] - t_crisis, recortada - fila * separacion_uv, color='black', linewidth=0.6)\n"
     "    ax.set_yticks([-fila * separacion_uv for fila in range(len(idx))])\n"
     "    ax.set_yticklabels(canales, fontsize=8)\n"
     "    ax.set_ylim(-(len(idx) - 0.2) * separacion_uv, separacion_uv * 1.2)\n"
     "    ax.set_xlim(t_ini - t_crisis, t_fin - t_crisis)\n"
     "    return canales\n"
     "\n\n",
     ""),
    ("dibujar_canales(ax, t_crisis - 10, t_fin_crisis + 8, SEPARACION_UV, senal=senal_trazado_uv)",
     "dibujar_canales_apilados(ax, senal_trazado_uv, tiempos, tcp.ch_names, t_crisis - 10, t_fin_crisis + 8, SEPARACION_UV,\n"
     "                         t_cero=t_crisis)"),
    ("dibujar_canales(ax_zoom, centro - 1.5, centro + 1.5, escala_zoom, canales=canales_zoom)",
     "dibujar_canales_apilados(ax_zoom, senal_uv, tiempos, tcp.ch_names, centro - 1.5, centro + 1.5, escala_zoom,\n"
     "                         t_cero=t_crisis, canales=canales_zoom)"),

    # 4) §11: espectro, fondo 1/f y frecuencia característica pasan a tfm_comun/senal/firma_crisis.py
    ("def espectro_medio(t_ini, t_fin):\n"
     "    # Espectro de Welch (µV²/Hz) entre t_ini y t_fin, medio de los 22 canales\n"
     "    tramo_t = (tiempos >= t_ini) & (tiempos < t_fin)\n"
     "    frecs, psd = signal.welch(senal_uv[:, tramo_t], fs=FS, nperseg=int(2 * FS))   # trozos de 2 s\n"
     "    return frecs, psd.mean(axis=0)\n"
     "\n\n"
     "def fondo_1f(frecs, psd, rango=(1, 30)):\n"
     "    # Recta del fondo 1/f: ajuste lineal de log10(potencia) frente a log10(frecuencia) dentro del rango.\n"
     "    # Devuelve una función que da la potencia del fondo a cualquier frecuencia\n"
     "    banda = (frecs >= rango[0]) & (frecs <= rango[1])\n"
     "    pendiente, corte = np.polyfit(np.log10(frecs[banda]), np.log10(psd[banda]), 1)\n"
     "    return lambda f: 10 ** (corte + pendiente * np.log10(f))\n"
     "\n\n"
     "def frecuencia_caracteristica(frecs, psd, rango=(1, 30)):\n"
     "    # Frecuencia del pico que más sobresale del fondo 1/f (mayor cociente potencia / fondo)\n"
     "    banda = (frecs >= rango[0]) & (frecs <= rango[1])\n"
     "    sobre_fondo = psd[banda] / fondo_1f(frecs, psd, rango)(frecs[banda])\n"
     "    return frecs[banda][sobre_fondo.argmax()]\n"
     "\n\n",
     "# Espectro de cada tramo, fondo 1/f y frecuencia característica: tfm_comun/senal/firma_crisis.py\n"),
    ("espectros = {nombre: espectro_medio(*t) for nombre, t in tramos.items()}",
     "espectros = {nombre: espectro_tramo(senal_uv, tiempos, FS, *t) for nombre, t in tramos.items()}"),
    ("    f, p = espectro_medio(c.inicio_s, c.fin_s)",
     "    f, p = espectro_tramo(senal_uv, tiempos, FS, c.inicio_s, c.fin_s)"),

    # 5) §15.3: potencia_por_canal pasa a tfm_comun/senal/firma_crisis.py
    ("\n\ndef potencia_por_canal(t_ini, t_fin, frecuencia):\n"
     "    # Potencia de Welch de cada canal TCP a una frecuencia (µV²/Hz)\n"
     "    tramo_t = (tiempos >= t_ini) & (tiempos < t_fin)\n"
     "    f, psd = signal.welch(senal_uv[:, tramo_t], fs=FS, nperseg=int(2 * FS))\n"
     "    return pd.Series(psd[:, np.argmin(np.abs(f - frecuencia))], index=tcp.ch_names)",
     ""),
    ("cociente = (potencia_por_canal(*tramos['preictal'], frec_caracteristica)\n"
     "            / potencia_por_canal(*tramos['interictal'], frec_caracteristica)).sort_values(ascending=False)",
     "cociente = (potencia_por_canal(senal_uv, tiempos, FS, tcp.ch_names, *tramos['preictal'], frec_caracteristica)\n"
     "            / potencia_por_canal(senal_uv, tiempos, FS, tcp.ch_names, *tramos['interictal'], frec_caracteristica)\n"
     "            ).sort_values(ascending=False)"),
]

# Funciones que ya no vienen de una celda anterior: se quitan de los recuadros "📦 Variables de celdas anteriores"
FUNCIONES_QUITADAS = ['dibujar_canales', 'espectro_medio', 'frecuencia_caracteristica', 'fondo_1f', 'potencia_por_canal']


def quitar_de_recuadros(texto):
    """Quita los <li> de los recuadros de variables que hablan de una función que ya está en tfm_comun."""
    for nombre in FUNCIONES_QUITADAS:
        texto = re.sub(rf'<li[^>]*><code[^>]*>{nombre}</code>.*?</li>', '', texto)
    return texto


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--aplicar', action='store_true', help='escribir los cambios (sin esto, solo simula)')
    aplicar = parser.parse_args().aplicar
    print(f'Notebook: {NOTEBOOK.relative_to(RUTA_ALMA)}  |  {"APLICAR" if aplicar else "SIMULACIÓN (no se escribe nada)"}\n')
    assert NOTEBOOK.exists(), f'No encuentro {NOTEBOOK}'

    nb = json.loads(NOTEBOOK.read_text(encoding='utf-8'))
    celdas_codigo = [c for c in nb['cells'] if c['cell_type'] == 'code']
    hechos, saltados, problemas = 0, 0, []

    for antes, despues in CAMBIOS_CODIGO:
        donde = [c for c in celdas_codigo if antes in ''.join(c['source'])]
        if despues.strip() and any(despues in ''.join(c['source']) for c in celdas_codigo):
            saltados += 1
            print(f'[YA ESTABA] {despues.strip().splitlines()[0][:90]}')
        elif len(donde) == 1 and ''.join(donde[0]['source']).count(antes) == 1:
            texto = ''.join(donde[0]['source']).replace(antes, despues)
            donde[0]['source'] = texto.splitlines(keepends=True)
            hechos += 1
            print(f'[CAMBIO] {antes.strip().splitlines()[0][:90]}')
        elif not donde and not despues.strip():
            saltados += 1
            print(f'[YA ESTABA] (quitado) {antes.strip().splitlines()[0][:80]}')
        else:
            problemas.append(antes.strip().splitlines()[0])
            print(f'[PROBLEMA] no lo encuentro (o está más de una vez): {antes.strip().splitlines()[0][:90]}')

    for celda in nb['cells']:
        if celda['cell_type'] == 'markdown':
            texto = ''.join(celda['source'])
            nuevo = quitar_de_recuadros(texto)
            if nuevo != texto:
                celda['source'] = nuevo.splitlines(keepends=True)
                hechos += 1
                print('[CAMBIO] recuadro de variables: quitadas las funciones que ahora están en tfm_comun')

    # Comprobación: que no quede ninguna llamada a las funciones viejas
    codigo = '\n'.join(''.join(c['source']) for c in celdas_codigo)
    restos = re.findall(r'\b(espectro_medio|dibujar_canales)\(', codigo)
    if restos:
        problemas.append(f'quedan llamadas viejas: {sorted(set(restos))}')

    print(f'\nCambios: {hechos} | ya estaban: {saltados} | problemas: {len(problemas)}')
    if problemas:
        print('NO SE ESCRIBE NADA: revisa los problemas de arriba.')
        return 1
    if aplicar and hechos:
        shutil.copy2(NOTEBOOK, COPIA)
        NOTEBOOK.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
        print(f'Escrito. Copia de antes: {COPIA.relative_to(RUTA_ALMA)}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
