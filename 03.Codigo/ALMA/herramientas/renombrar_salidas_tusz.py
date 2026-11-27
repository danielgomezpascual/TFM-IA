"""
Renombrar las salidas de 🏥 TUSZ con '_tusz' al final del nombre (crisis.csv -> crisis_tusz.csv).

Motivo para cambiar: que cambie la regla de nombres de las salidas por corpus.

Por qué
=======
Las salidas de 🧒 CHB-MIT ya llevan '_chbmit' (crisis_chbmit.csv). Con '_tusz' en las de TUSZ, los dos corpus
nunca generan ficheros con el mismo nombre.

Alcance (decidido el 2026-11-23)
================================
Solo los nombres FIJOS que escribe el código de TUSZ (los notebooks de fase_0X/tusz/ y herramientas/, y los
módulos de tfm_comun que son solo de TUSZ). Los nombres que construyen las funciones COMUNES de tfm_comun
(paquetes dev.npy, características, modelos .pt, registro de experimentos...) se quedan igual: esas funciones
las usará también CHB-MIT, y ya guardan en carpetas por corpus. Se les añadirá un parámetro 'corpus' cuando
CHB-MIT llegue a la Fase 2.

Un nombre se renombra solo si es seguro, es decir, si:
    1) el código de TUSZ lo escribe tal cual ('crisis.csv');
    2) ninguna función común de tfm_comun lo usa como ruta, es decir, como texto entero entre comillas
       ('ventanas.csv'); los mensajes, comentarios y docstrings no cuentan;
    3) ningún nombre construido en el código (f'pliegues_{g}.csv') puede dar ese nombre;
    4) no está en una carpeta donde hay ficheros que el código construye (p. ej.
       paquetes/general/: dev.npy junto a dev_indice.csv, que salen de f'{split}.npy'). Las figuras (.png)
       no cuentan para esta regla: los .png que no salen tal cual son copias de imágenes explicativas.
Si no cumple alguna, no se toca ni en el disco ni en el código, y sale en el informe con el motivo.

Qué cambia
==========
- En el disco: outputs/fase_0X/tusz/** (todas las copias del nombre).
- En el código de TUSZ: las celdas (código y texto) de los notebooks y los módulos de TUSZ de tfm_comun.
  En los módulos comunes, solo las líneas que apuntan a salidas de TUSZ (las que usan RUTA_..._TUSZ).
- En los .json de outputs/fase_0X/tusz que guardan rutas con esos nombres.
No toca: las salidas de las celdas, los README, las imágenes (img/), .venv, ni nada de CHB-MIT.

Uso (desde la carpeta ALMA, con el Python del proyecto)
=======================================================
    .venv\\Scripts\\python herramientas\\renombrar_salidas_tusz.py            -> SIMULACIÓN (no escribe nada)
    .venv\\Scripts\\python herramientas\\renombrar_salidas_tusz.py --aplicar  -> aplica
Se puede ejecutar varias veces: lo que ya acaba en '_tusz' no se vuelve a cambiar.
Antes de aplicar: cerrar Jupyter, VS Code y PyCharm, y tener el código en Git (commit) para poder deshacer.
"""

import argparse
import ast
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

RUTA_ALMA = Path(__file__).resolve().parents[1]
RUTA_OUTPUTS = RUTA_ALMA / 'outputs'
SUFIJO = '_tusz'

# Extensiones de las salidas que se renombran
EXTENSIONES = {'.csv', '.json', '.npy', '.npz', '.png', '.pt', '.pth', '.parquet', '.pkl', '.joblib', '.txt',
               '.html', '.svg', '.pdf'}

# Módulos de tfm_comun que son solo de TUSZ (se cambian enteros)
MODULOS_TUSZ = {
    Path('tfm_comun/prediccion/atajo_grabacion.py'),
    Path('tfm_comun/prediccion/tokens_vecinos.py'),
    Path('tfm_comun/prediccion/por_paciente.py'),
}
# Módulos que no se tocan nunca
MODULOS_EXCLUIDOS = {
    Path('tfm_comun/prediccion/crisis_lideres.py'),     # CHB-MIT
    Path('tfm_comun/prediccion/umbrales_chbmit.py'),    # CHB-MIT
    Path('tfm_comun/entorno/rutas.py'),                 # se cambia a mano si hace falta
}
CARPETAS_IGNORADAS = {'.venv', '.ipynb_checkpoints', '__pycache__', 'chbmit', 'comun'}
LINEA_TUSZ = re.compile(r'_TUSZ\b')


# ======================================================================================
# Código
# ======================================================================================
def notebooks_tusz():
    """Notebooks de TUSZ: fase_0X/tusz/ y herramientas/ (el visor lee salidas de TUSZ)."""
    return sorted(list(RUTA_ALMA.glob('fase_0*/tusz/*.ipynb')) + list(RUTA_ALMA.glob('herramientas/*.ipynb')))


def modulos_tfm_comun():
    """(ruta, es_de_tusz) de cada .py de tfm_comun, sin lo de CHB-MIT ni los excluidos."""
    for ruta in sorted((RUTA_ALMA / 'tfm_comun').rglob('*.py')):
        relativa = ruta.relative_to(RUTA_ALMA)
        if relativa in MODULOS_EXCLUIDOS or CARPETAS_IGNORADAS & set(relativa.parts[:-1]):
            continue
        yield ruta, (relativa in MODULOS_TUSZ or 'tusz' in relativa.parts)


def texto_notebook(ruta):
    nb = json.loads(ruta.read_text(encoding='utf-8'))
    return '\n'.join(''.join(c.get('source', [])) for c in nb['cells'])


def lineas_docstring(texto):
    """Números de línea (desde 1) que son docstrings o comentarios: no cuentan como uso en el código."""
    lineas = set()
    try:
        arbol = ast.parse(texto)
    except SyntaxError:
        return lineas
    for nodo in ast.walk(arbol):
        if isinstance(nodo, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and nodo.body:
            primero = nodo.body[0]
            if isinstance(primero, ast.Expr) and isinstance(getattr(primero, 'value', None), ast.Constant) \
                    and isinstance(primero.value.value, str):
                lineas.update(range(primero.lineno, primero.end_lineno + 1))
    for i, linea in enumerate(texto.splitlines(), 1):
        if linea.strip().startswith('#'):
            lineas.add(i)
    return lineas


def partes_codigo_comun(texto):
    """De un módulo común: (líneas de código que NO son de TUSZ, líneas que SÍ apuntan a salidas de TUSZ)."""
    docs = lineas_docstring(texto)
    comun, de_tusz = [], []
    for i, linea in enumerate(texto.splitlines(), 1):
        if i in docs:
            continue
        (de_tusz if LINEA_TUSZ.search(linea) else comun).append(linea.split('#')[0])
    return '\n'.join(comun), '\n'.join(de_tusz)


def nombre_nuevo(nombre):
    ruta = Path(nombre)
    return f'{ruta.stem}{SUFIJO}{ruta.suffix}'


def patron(nombres):
    """Un nombre tal cual, sin letras pegadas delante ni detrás (vale después de / o de comillas)."""
    alternativas = '|'.join(re.escape(n) for n in sorted(nombres, key=len, reverse=True))
    # (?<!img/): las imágenes explicativas de img/ e imagenes/ (alguna se llama igual que una figura) no se tocan
    return re.compile(rf'(?<![\w\-.])(?<!img/)(?<!imagenes/)({alternativas})(?![\w])')


_EXT = '|'.join(e[1:] for e in sorted(EXTENSIONES))
# Cualquier nombre de fichero escrito tal cual (para buscarlos todos de una vez, no uno a uno)
NOMBRE_SUELTO = re.compile(rf'(?<![\w\-.])(?<!img/)(?<!imagenes/)([\w\-]+\.(?:{_EXT}))(?![\w])')
# Un nombre de fichero como texto entero entre comillas: 'ventanas.csv' (así se usa como ruta)
NOMBRE_ENTRE_COMILLAS = re.compile(rf"""(['"])([\w\-]+\.(?:{_EXT}))\1""")

PLANTILLA = re.compile(r"""f(['"])([^'"\n]*\{[^'"\n]*\.(?:csv|json|npy|npz|png|pt|pth|parquet|pkl|joblib|txt))\1""")


def plantillas(texto):
    """Nombres construidos en el código (f'pliegues_{g}.csv'): (texto de la plantilla, regex del nombre)."""
    salida = []
    for m in PLANTILLA.finditer(texto):
        ultimo = re.split(r'[/\\]', m.group(2))[-1]
        trozos = re.split(r'\{[^}]*\}', ultimo)
        fijo = ''.join(trozos)
        extension = Path(ultimo).suffix
        letras = re.sub(r'[^A-Za-z0-9]', '', fijo[:-len(extension)] if extension else fijo)
        if '{' not in ultimo or len(letras) < 3:
            continue        # f'{x}.csv' o f'{a}_{b}.csv' no dicen nada del nombre: lo cubre la regla de carpetas
        salida.append((m.group(0), re.compile('^' + '.+'.join(re.escape(t) for t in trozos) + '$')))
    return salida


# ======================================================================================
# Programa
# ======================================================================================
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--aplicar', action='store_true', help='escribir los cambios (sin esto, solo simula)')
    args = parser.parse_args()
    print(f'Modo: {"APLICANDO" if args.aplicar else "SIMULACIÓN (no se escribe nada; añade --aplicar)"}')
    print(f'ALMA: {RUTA_ALMA}\n')

    # 1) Salidas de TUSZ, agrupadas por nombre
    por_nombre = defaultdict(list)
    for carpeta in sorted(RUTA_OUTPUTS.glob('fase_0*/tusz')):
        for ruta in sorted(carpeta.rglob('*')):
            if ruta.is_file() and ruta.suffix.lower() in EXTENSIONES and not ruta.stem.endswith(SUFIJO):
                por_nombre[ruta.name].append(ruta)
    print(f'Salidas de TUSZ sin "{SUFIJO}": {sum(len(v) for v in por_nombre.values())} ficheros, '
          f'{len(por_nombre)} nombres distintos.\n', flush=True)

    # 2) El código: de TUSZ y común
    texto_tusz, texto_comun, todas_plantillas = [], [], []
    modulos = list(modulos_tfm_comun())
    for ruta in notebooks_tusz():
        texto = texto_notebook(ruta)
        texto_tusz.append(texto)
        todas_plantillas += plantillas(texto)
    for ruta, es_de_tusz in modulos:
        texto = ruta.read_text(encoding='utf-8')
        todas_plantillas += plantillas(texto)
        if es_de_tusz:
            texto_tusz.append(texto)
        else:
            comun, de_tusz = partes_codigo_comun(texto)
            texto_comun.append(comun)
            texto_tusz.append(de_tusz)
    texto_tusz, texto_comun = '\n'.join(texto_tusz), '\n'.join(texto_comun)

    # 3) Qué nombres se pueden renombrar sin romper nada
    nombres_tusz = {m.group(1) for m in NOMBRE_SUELTO.finditer(texto_tusz)}
    nombres_comun = {m.group(2) for m in NOMBRE_ENTRE_COMILLAS.finditer(texto_comun)}
    literales = set(por_nombre) & nombres_tusz
    motivo = {}
    for n in sorted(por_nombre):
        if n not in literales:
            motivo[n] = 'el código de TUSZ no lo escribe tal cual (lo construye)'
        elif n in nombres_comun:
            motivo[n] = 'lo usa una función común de tfm_comun'
        else:
            plantilla = next((p for p, rx in todas_plantillas if rx.match(n)), None)
            if plantilla:
                motivo[n] = f'también puede salir de {plantilla}'
    # Regla de carpetas: si en una carpeta hay ficheros construidos (no .png), nada de esa carpeta se toca
    mixtas = {r.parent for n in por_nombre if n not in literales for r in por_nombre[n] if r.suffix != '.png'}
    for n in sorted(literales):
        if n not in motivo:
            carpeta = next((r.parent for r in por_nombre[n] if r.suffix != '.png' and r.parent in mixtas), None)
            if carpeta:
                motivo[n] = f'comparte carpeta con nombres construidos ({carpeta.relative_to(RUTA_ALMA)})'
    renombrar = sorted(n for n in literales if n not in motivo)

    # 4) Renombrar en el disco
    print('=== 1. Salidas que se renombran ===')
    hechos = 0
    for nombre in renombrar:
        rutas = por_nombre[nombre]
        print(f'{nombre:45} -> {nombre_nuevo(nombre):50} ({len(rutas)} fichero{"s" if len(rutas) > 1 else ""})')
        for ruta in rutas:
            destino = ruta.with_name(nombre_nuevo(nombre))
            if destino.exists():
                print(f'   [AVISO] ya existe {destino.relative_to(RUTA_ALMA)}: no se toca {ruta.relative_to(RUTA_ALMA)}')
                continue
            if args.aplicar:
                ruta.rename(destino)
            hechos += 1
    print(f'\nFicheros renombrados: {hechos}\n')

    # 5) Lo que no se toca, con su motivo (agrupado por carpeta para que se lea bien)
    print('=== 2. Salidas que se quedan igual (con el motivo) ===')
    grupos = defaultdict(list)
    for nombre, razon in motivo.items():
        for ruta in por_nombre[nombre]:
            grupos[(str(ruta.parent.relative_to(RUTA_ALMA)), razon)].append(nombre)
    for (carpeta, razon), nombres in sorted(grupos.items()):
        ejemplos = ', '.join(sorted(set(nombres))[:3]) + (' ...' if len(set(nombres)) > 3 else '')
        print(f'{carpeta}\n   {len(nombres):4} ficheros · {razon}\n   p. ej.: {ejemplos}')
    print()

    # 6) Código de TUSZ: cambiar los nombres renombrados
    print('=== 3. Código que cambia ===')
    regla = patron(renombrar) if renombrar else None
    total = 0

    def cambiar(texto):
        return regla.subn(lambda m: nombre_nuevo(m.group(1)), texto)

    for ruta in notebooks_tusz():
        if regla is None:
            break
        nb = json.loads(ruta.read_text(encoding='utf-8'))
        n = 0
        for celda in nb['cells']:
            fuente = ''.join(celda.get('source', []))
            nueva, k = cambiar(fuente)
            if k:
                celda['source'] = nueva.splitlines(keepends=True)
                n += k
        if n:
            total += n
            print(f'{str(ruta.relative_to(RUTA_ALMA)):60} {n:4} cambios')
            if args.aplicar:
                ruta.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + '\n', encoding='utf-8', newline='\n')
    for ruta, es_de_tusz in modulos:
        if regla is None:
            break
        texto = ruta.read_text(encoding='utf-8')
        if es_de_tusz:
            nuevo, n = cambiar(texto)
        else:   # módulo común: solo las líneas que apuntan a salidas de TUSZ (y sus docstrings, no)
            docs = lineas_docstring(texto)
            lineas, n = [], 0
            for i, linea in enumerate(texto.splitlines(keepends=True), 1):
                if i not in docs and LINEA_TUSZ.search(linea):
                    linea, k = cambiar(linea)
                    n += k
                lineas.append(linea)
            nuevo = ''.join(lineas)
        if n:
            total += n
            print(f'{str(ruta.relative_to(RUTA_ALMA)):60} {n:4} cambios')
            if args.aplicar:
                ruta.write_text(nuevo, encoding='utf-8', newline='\n')
    print(f'\nCódigo: {total} cambios.\n')

    # 7) .json de outputs/fase_0X/tusz que guardan rutas con los nombres viejos
    print('=== 4. .json de outputs/fase_0X/tusz que guardan nombres renombrados ===')
    n_json = 0
    if regla is not None:
        for ruta in sorted(RUTA_OUTPUTS.glob('fase_0*/tusz/**/*.json')):
            texto = ruta.read_text(encoding='utf-8', errors='ignore')
            nuevo, n = cambiar(texto)
            if n:
                n_json += 1
                print(f'{ruta.relative_to(RUTA_ALMA)}  ({n})')
                if args.aplicar:
                    ruta.write_text(nuevo, encoding='utf-8', newline='\n')
    print(f'{n_json} ficheros .json.\n')

    # 8) Aviso: .csv pequeños que guardan nombres renombrados (no se cambian)
    if regla is not None:
        avisos = [r for r in sorted(RUTA_OUTPUTS.glob('fase_0*/tusz/**/*.csv')) if r.stat().st_size < 20e6
                  and regla.search(r.read_text(encoding='utf-8', errors='ignore'))]
        if avisos:
            print('[AVISO] Estos .csv guardan alguno de los nombres renombrados (no se cambian; revisar si se usan):')
            for r in avisos:
                print(f'   {r.relative_to(RUTA_ALMA)}')

    if not args.aplicar:
        print('\nNada escrito. Si todo cuadra, repite con --aplicar.')


if __name__ == '__main__':
    sys.exit(main())
