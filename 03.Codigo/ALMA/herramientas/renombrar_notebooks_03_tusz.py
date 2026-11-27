"""
Poner '_tusz' a lo que quedó sin sufijo en el F01.03 de 🏥 TUSZ: los dos notebooks, sus copias ejecutadas y la galería.

Motivo para cambiar: que aparezca otro fichero de TUSZ sin '_tusz' (se añade a RENOMBRAR y a CAMBIOS).

Por qué
=======
renombrar_salidas_tusz.py (2026-11-23) cambió los datos y las figuras de outputs/, pero no los .ipynb (no
estaban en sus extensiones) ni la carpeta img/ (la excluía a propósito). Por eso quedaron sin sufijo:
    fase_01/tusz/03_ejecutar_visualizaciones.ipynb   (el lanzador F01.03)
    fase_01/tusz/03v_visualizacion_crisis.ipynb      (el F01.03v; en CHB-MIT ya es ..._chbmit.ipynb)
    outputs/fase_01/tusz/03_visualizacion/<tipo>/03v_visualizacion_<tipo>_<nombre>.ipynb  (copias de papermill)
    fase_01/tusz/img/galeria_espectrogramas.png      (la genera el lanzador, §5)

Qué cambia
==========
1. En el disco: renombra esos ficheros (si el destino ya existe, avisa y no toca nada).
2. En el código y el texto, los nombres viejos por los nuevos:
       fase_01/tusz/*.ipynb (celdas de código y de texto) y fase_01/tusz/README.md
       herramientas/extraer_funciones_03v.py (apunta al F01.03v por su nombre)
   En el lanzador, además, sus salidas pasan a llevar '_tusz':
       f'03v_visualizacion_{tipo}_{nombre}.ipynb' -> f'03v_visualizacion_{tipo}_{nombre}_tusz.ipynb'
       img/galeria_espectrogramas.png             -> img/galeria_espectrogramas_tusz.png
   y se corrigen dos rutas mal escritas en su texto (outputs/fase_01/... y fase_01/img/ -> .../tusz/...).
No toca: las salidas de las celdas, nada de CHB-MIT ni las copias ejecutadas por dentro (se regeneran al relanzar).

Uso (desde la carpeta ALMA, con el Python del proyecto)
=======================================================
    .venv\\Scripts\\python herramientas\\renombrar_notebooks_03_tusz.py            -> SIMULACIÓN (no escribe nada)
    .venv\\Scripts\\python herramientas\\renombrar_notebooks_03_tusz.py --aplicar  -> aplica
Se puede ejecutar varias veces: lo que ya lleva '_tusz' no se vuelve a cambiar.
Antes de aplicar: cerrar Jupyter, VS Code y PyCharm, y hacer commit en Git para poder deshacer.
"""

import argparse
import json
import re
import sys
from pathlib import Path

RUTA_ALMA = Path(__file__).resolve().parents[1]
RUTA_FASE = RUTA_ALMA / 'fase_01' / 'tusz'
RUTA_VISUALIZACION = RUTA_ALMA / 'outputs' / 'fase_01' / 'tusz' / '03_visualizacion'

# 1) Ficheros que se renombran: (actual, nuevo)
RENOMBRAR = [
    (RUTA_FASE / '03_ejecutar_visualizaciones.ipynb', RUTA_FASE / '03_ejecutar_visualizaciones_tusz.ipynb'),
    (RUTA_FASE / '03v_visualizacion_crisis.ipynb', RUTA_FASE / '03v_visualizacion_crisis_tusz.ipynb'),
    (RUTA_FASE / 'img' / 'galeria_espectrogramas.png', RUTA_FASE / 'img' / 'galeria_espectrogramas_tusz.png'),
]
# Las copias ejecutadas por papermill, una por tipo: 03v_visualizacion_absz_ausencia.ipynb -> ..._tusz.ipynb
for copia in sorted(RUTA_VISUALIZACION.glob('*/03v_visualizacion_*.ipynb')):
    if not copia.stem.endswith('_tusz'):
        RENOMBRAR.append((copia, copia.with_name(f'{copia.stem}_tusz.ipynb')))

# 2) Cambios de texto: (regex, sustitución). Todas dejan igual lo que ya lleva '_tusz' (se puede repetir).
CAMBIOS = [
    # Rutas mal escritas en el texto del lanzador (van antes que el cambio de nombre de la galería)
    (re.compile(r'`fase_01/img/galeria_espectrogramas\.png`'), '`fase_01/tusz/img/galeria_espectrogramas_tusz.png`'),
    (re.compile(r'`outputs/fase_01/03_visualizacion/'), '`outputs/fase_01/tusz/03_visualizacion/'),
    # Los dos notebooks (sin tocar ..._chbmit ni lo que ya lleva _tusz)
    (re.compile(r'(?<![\w])03v_visualizacion_crisis(?![\w])'), '03v_visualizacion_crisis_tusz'),
    (re.compile(r'(?<![\w])03_ejecutar_visualizaciones(?![\w])'), '03_ejecutar_visualizaciones_tusz'),
    # Las copias ejecutadas: la plantilla del código y su descripción en el texto
    (re.compile(r'(03v_visualizacion_(?:\{tipo\}|<tipo>)_(?:\{nombre_para_fichero\(tipo\)\}|<nombre>))\.ipynb'),
     r'\1_tusz.ipynb'),
    # La galería
    (re.compile(r'(?<![\w])galeria_espectrogramas\.png'), 'galeria_espectrogramas_tusz.png'),
]


def cambiar(texto):
    total = 0
    for regla, nuevo in CAMBIOS:
        texto, n = regla.subn(nuevo, texto)
        total += n
    return texto, total


def ruta_corta(ruta):
    return str(ruta.relative_to(RUTA_ALMA))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--aplicar', action='store_true', help='escribir los cambios (sin esto, solo simula)')
    args = parser.parse_args()
    print(f'Modo: {"APLICANDO" if args.aplicar else "SIMULACIÓN (no se escribe nada; añade --aplicar)"}')
    print(f'ALMA: {RUTA_ALMA}\n')

    # 1) Contenido: primero se cambia el texto (en el fichero con su nombre actual) y luego se renombra
    print('=== 1. Código y texto que cambia ===')
    ficheros = sorted(RUTA_FASE.glob('*.ipynb')) + [RUTA_FASE / 'README.md',
                                                     RUTA_ALMA / 'herramientas' / 'extraer_funciones_03v.py']
    total = 0
    for ruta in ficheros:
        if not ruta.exists() or '.antes_de_extraer' in ruta.name:
            continue
        if ruta.suffix == '.ipynb':
            nb = json.loads(ruta.read_text(encoding='utf-8'))
            n = 0
            for i, celda in enumerate(nb['cells']):
                fuente = ''.join(celda.get('source', []))
                nueva, k = cambiar(fuente)
                if k:
                    celda['source'] = nueva.splitlines(keepends=True)
                    n += k
                    for viejo, nuevo in zip(fuente.splitlines(), nueva.splitlines()):
                        if viejo != nuevo:
                            print(f'   celda {i:3} ({celda["cell_type"]}): {nuevo.strip()[:150]}')
            if n and args.aplicar:
                ruta.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + '\n', encoding='utf-8', newline='\n')
        else:
            texto = ruta.read_text(encoding='utf-8')
            nuevo_texto, n = cambiar(texto)
            for i, (viejo, nuevo) in enumerate(zip(texto.splitlines(), nuevo_texto.splitlines()), 1):
                if viejo != nuevo:
                    print(f'   línea {i:4}: {nuevo.strip()[:150]}')
            if n and args.aplicar:
                ruta.write_text(nuevo_texto, encoding='utf-8', newline='\n')
        if n:
            print(f'-> {ruta_corta(ruta)}: {n} cambios\n')
            total += n
    print(f'Código y texto: {total} cambios.\n')

    # 2) Renombrar en el disco
    print('=== 2. Ficheros que se renombran ===')
    hechos = 0
    for actual, nuevo in RENOMBRAR:
        if not actual.exists():
            if nuevo.exists():
                print(f'   (ya hecho) {ruta_corta(nuevo)}')
            else:
                print(f'   [AVISO] no existe {ruta_corta(actual)}')
            continue
        if nuevo.exists():
            print(f'   [AVISO] ya existe {ruta_corta(nuevo)}: no se toca {ruta_corta(actual)}')
            continue
        print(f'   {ruta_corta(actual)}\n      -> {nuevo.name}')
        if args.aplicar:
            actual.rename(nuevo)
        hechos += 1
    print(f'\nFicheros renombrados: {hechos}\n')

    # 3) Aviso: figuras que ningún código genera ya (restos de ejecuciones antiguas)
    restos = sorted(RUTA_VISUALIZACION.glob('*/figuras/esquema_periodos.png'))
    if restos:
        print('=== 3. [AVISO] Restos que el F01.03v ya no genera (no se tocan; se pueden borrar a mano) ===')
        for r in restos:
            print(f'   {ruta_corta(r)}')
        print()

    if not args.aplicar:
        print('Nada escrito. Si todo cuadra, repite con --aplicar.')


if __name__ == '__main__':
    sys.exit(main())
