"""
Comprobar que todos los imports del TFM funcionan (después de mover o renombrar cosas).

Motivo para cambiar: que cambie qué se comprueba después de una reorganización.

Qué hace
========
    1. Importa TODOS los módulos de tfm_comun/ (si alguno falla, dice cuál y por qué).
    2. Ejecuta las líneas de import de tfm_comun de cada notebook (fase_0X/ y herramientas/), sin ejecutar
       el resto del notebook. Si un notebook pide algo que ya no existe, lo dice.
    3. Busca nombres viejos que ya no deberían aparecer (lista NOMBRES_VIEJOS).
No escribe nada. Termina con código 0 si todo va bien y 1 si algo falla.

Uso (desde la carpeta ALMA):
    .venv\\Scripts\\python herramientas\\comprobar_imports.py
"""

import importlib
import json
import pkgutil
import re
import sys
import traceback
from pathlib import Path

RUTA_ALMA = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RUTA_ALMA))

CARPETAS_IGNORADAS = {'.venv', 'outputs', '.ipynb_checkpoints', '__pycache__', '.idea', '.claude'}
PREFIJO_IGNORADO = 'paso_'

# Nombres que, tras las reorganizaciones, ya no deberían aparecer en el código
NOMBRES_VIEJOS = [
    r'tfm_comun\.dataset\.(edf|anotaciones|particiones|catalogo)\b(?!\.)',
    r'\bleer_edf_tusz\b',
    r'\bRUTA_(OUTPUTS_FASE_0\d|FASE_0\d|SENALES|PAQUETES|CARACTERISTICAS)\b(?!_)',
    r'00\.TUSZ',
    r'\bespectro_medio\(', r'\bdibujar_canales\(',     # funciones del 03v de TUSZ que pasaron a tfm_comun (2026-11-21)
]

IMPORT_TFM = re.compile(r'^[ \t]*(from[ \t]+tfm_comun[\w.]*[ \t]+import[ \t]+(?:\([^)]*\)|[^\n]*)'
                        r'|import[ \t]+tfm_comun[^\n]*)', re.MULTILINE)


def ficheros(sufijo):
    for ruta in sorted(RUTA_ALMA.rglob(f'*{sufijo}')):
        partes = ruta.relative_to(RUTA_ALMA).parts
        if CARPETAS_IGNORADAS & set(partes) or any(p.startswith(PREFIJO_IGNORADO) for p in partes):
            continue
        if '.antes_de_' in ruta.name:     # copias de seguridad que dejan los scripts de herramientas/
            continue
        yield ruta


def comprobar_modulos():
    import tfm_comun
    fallos = []
    modulos = [m.name for m in pkgutil.walk_packages(tfm_comun.__path__, 'tfm_comun.')]
    for nombre in modulos:
        try:
            importlib.import_module(nombre)
        except Exception as e:  # noqa: BLE001 (queremos ver cualquier fallo)
            fallos.append((nombre, f'{type(e).__name__}: {e}'))
    print(f'1) Módulos de tfm_comun: {len(modulos) - len(fallos)} de {len(modulos)} se importan bien.')
    for nombre, error in fallos:
        print(f'   [ERROR] {nombre}: {error}')
    return not fallos


def comprobar_notebooks():
    fallos = []
    notebooks = list(ficheros('.ipynb'))
    for ruta in notebooks:
        nb = json.loads(ruta.read_text(encoding='utf-8'))
        codigo = '\n'.join(''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code')
        for linea in IMPORT_TFM.findall(codigo):
            try:
                exec(linea.strip(), {})
            except Exception as e:  # noqa: BLE001
                fallos.append((ruta.relative_to(RUTA_ALMA), ' '.join(linea.split()), f'{type(e).__name__}: {e}'))
    print(f'2) Imports de tfm_comun en {len(notebooks)} notebooks: {len(fallos)} fallos.')
    for ruta, linea, error in fallos:
        print(f'   [ERROR] {ruta}\n           {linea[:120]}\n           {error}')
    return not fallos


def comprobar_nombres_viejos():
    patron = re.compile('|'.join(NOMBRES_VIEJOS))
    restos = []
    for ruta in list(ficheros('.py')) + list(ficheros('.ipynb')):
        if ruta.name in ('actualizar_referencias.py', 'comprobar_imports.py'):
            continue
        texto = ruta.read_text(encoding='utf-8')
        if ruta.suffix == '.ipynb':
            texto = '\n'.join(''.join(c['source']) for c in json.loads(texto)['cells'])
        for n, linea in enumerate(texto.splitlines(), 1):
            if patron.search(linea):
                restos.append((ruta.relative_to(RUTA_ALMA), n, linea.strip()))
    print(f'3) Nombres viejos que quedan en el código: {len(restos)}.')
    for ruta, n, linea in restos[:30]:
        print(f'   [AVISO] {ruta}:{n}: {linea[:110]}')
    return not restos


def main():
    print(f'ALMA: {RUTA_ALMA}\n')
    try:
        ok = [comprobar_modulos(), comprobar_notebooks(), comprobar_nombres_viejos()]
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        return 1
    print('\nTODO CORRECTO' if all(ok) else '\nHAY COSAS QUE REVISAR (arriba)')
    return 0 if all(ok[:2]) else 1


if __name__ == '__main__':
    sys.exit(main())
