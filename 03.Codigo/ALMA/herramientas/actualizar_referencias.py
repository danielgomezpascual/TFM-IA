"""
Actualizar referencias del código del TFM después de mover carpetas, módulos o renombrar cosas.

Motivo para cambiar: que haya una reorganización nueva (se añade un PASO a la lista PASOS).

Qué hace
========
Recorre el código de ALMA (notebooks de fase_0X/ y herramientas/, y los .py de tfm_comun/) y cambia, según
las reglas del paso elegido (en este orden):
    - mover_nombres:  nombres que pasan de un módulo a otro. Reparte los imports: si una línea
                      'from A import x, y' tiene x que se va a B, queda 'from A import y' + 'from B import x'.
    - modulos:        módulos enteros que se mueven (tfm_comun.dataset.edf -> tfm_comun.dataset.tusz.edf).
    - nombres:        identificadores que se renombran (RUTA_SENALES -> RUTA_SENALES_TUSZ). En el código y en
                      el texto de los notebooks (así los recuadros "📦 Variables..." quedan bien).
    - textos:         expresiones regulares para el código y el texto (p. ej. rutas de ficheros en los comentarios).
    - codigo:         expresiones regulares que solo se aplican al código (rutas escritas entre comillas).
    - salidas_json:   expresiones regulares para los configuracion.json que ya hay en outputs/ (rutas guardadas),
                      para no tener que volver a ejecutar los notebooks.
No toca: las salidas de las celdas, los README, la carpeta .venv, las carpetas herramientas/paso_* ni el
propio rutas.py (ese se cambia a mano).

Uso (desde la carpeta ALMA, con el Python del proyecto)
=======================================================
    .venv\\Scripts\\python herramientas\\actualizar_referencias.py --paso D
        -> SIMULACIÓN: enseña qué cambiaría en cada fichero, sin escribir nada.
    .venv\\Scripts\\python herramientas\\actualizar_referencias.py --paso D --aplicar
        -> aplica los cambios.
Se puede ejecutar varias veces: las reglas no vuelven a cambiar lo que ya está cambiado.
Antes de aplicar, conviene tener el código guardado en Git (commit) para poder deshacer.
"""

import argparse
import json
import re
import sys
from pathlib import Path

RUTA_ALMA = Path(__file__).resolve().parents[1]
RUTA_OUTPUTS = RUTA_ALMA / 'outputs'

# Ficheros que nunca se tocan
EXCLUIDOS = {
    RUTA_ALMA / 'tfm_comun' / 'entorno' / 'rutas.py',
    Path(__file__).resolve(),
}
CARPETAS_IGNORADAS = {'.venv', 'outputs', '.ipynb_checkpoints', '__pycache__', '.idea', '.claude'}
PREFIJO_IGNORADO = 'paso_'   # herramientas/paso_D/...: copias de trabajo de cada paso

SEP_JSON = r'(?:\\\\|/)'   # separador de carpetas tal como queda escrito dentro de un .json: \\ o /


# ======================================================================================
# PASOS de la reorganización. Para una reorganización nueva, añadir aquí su paso.
# ======================================================================================
PASOS = {
    # Paso C (2026-11-20): notebooks y salidas de TUSZ en fase_0X/tusz/ y outputs/fase_0X/tusz/
    'C': {
        'descripcion': 'Rutas por corpus: constantes de TUSZ con _TUSZ y rutas "fase_0X/..." -> "fase_0X/tusz/..."',
        'nombres': {
            'RUTA_FASE_01': 'RUTA_FASE_01_TUSZ',
            'RUTA_FASE_02': 'RUTA_FASE_02_TUSZ',
            'RUTA_FASE_03': 'RUTA_FASE_03_TUSZ',
            'RUTA_OUTPUTS_FASE_01': 'RUTA_OUTPUTS_FASE_01_TUSZ',
            'RUTA_OUTPUTS_FASE_02': 'RUTA_OUTPUTS_FASE_02_TUSZ',
            'RUTA_OUTPUTS_FASE_03': 'RUTA_OUTPUTS_FASE_03_TUSZ',
            'RUTA_SENALES': 'RUTA_SENALES_TUSZ',
            'RUTA_PAQUETES': 'RUTA_PAQUETES_TUSZ',
            'RUTA_CARACTERISTICAS': 'RUTA_CARACTERISTICAS_TUSZ',
        },
        'codigo': [
            # 'fase_03/{CONJUNTO}/...'  ->  'fase_03/tusz/{CONJUNTO}/...'   (también con f'' y "")
            (r"""(['"])fase_0(\d)/(?!tusz/|chbmit/|comun/)""", r'\1fase_0\2/tusz/'),
        ],
        'salidas_json': [
            # rutas absolutas: ...\outputs\fase_02\02_preprocesado  ->  ...\outputs\fase_02\tusz\02_preprocesado
            (rf'(outputs{SEP_JSON})(fase_0\d)({SEP_JSON})(?!tusz|chbmit|comun)', r'\1\2\3tusz\3'),
            # rutas relativas a outputs/: "fase_03/general/..."  ->  "fase_03/tusz/general/..."
            (r'"(fase_0\d)/(?!tusz/|chbmit/|comun/)', r'"\1/tusz/'),
            # el corpus: ...\00.TUSZ\v2.0.6  ->  ...\00.Corpus\TUSZ\v2.0.6
            (rf'00\.TUSZ({SEP_JSON})', r'00.Corpus\1TUSZ\1'),
        ],
    },

    # Paso D (2026-11-20): lo propio de TUSZ pasa a tfm_comun/dataset/tusz/; lo común se queda en dataset/
    'D': {
        'descripcion': 'Módulos de TUSZ a tfm_comun/dataset/tusz/ y leer_edf_tusz() -> leer_edf()',
        'mover_nombres': {
            # (módulo de antes, nombre): módulo nuevo
            ('tfm_comun.dataset.canales', 'REFERENCIAS'): 'tfm_comun.dataset.tusz.canales',
            ('tfm_comun.dataset.canales', 'MONTAJES_TUSZ'): 'tfm_comun.dataset.tusz.canales',
            ('tfm_comun.dataset.canales', 'referencia_canal'): 'tfm_comun.dataset.tusz.canales',
            ('tfm_comun.dataset.canales', 'limpiar_nombre_canal'): 'tfm_comun.dataset.tusz.canales',
            ('tfm_comun.entorno.rutas', 'buscar_edf'): 'tfm_comun.dataset.tusz.ficheros',
            ('tfm_comun.entorno.rutas', 'indice_edf'): 'tfm_comun.dataset.tusz.ficheros',
        },
        'modulos': {
            'tfm_comun.dataset.edf': 'tfm_comun.dataset.tusz.edf',
            'tfm_comun.dataset.anotaciones': 'tfm_comun.dataset.tusz.anotaciones',
            'tfm_comun.dataset.particiones': 'tfm_comun.dataset.tusz.particiones',
            'tfm_comun.dataset.catalogo': 'tfm_comun.dataset.tusz.catalogo',
        },
        'nombres': {
            'leer_edf_tusz': 'leer_edf',
        },
        'textos': [
            # rutas de los ficheros en comentarios y explicaciones: dataset/edf.py -> dataset/tusz/edf.py
            (r'dataset/(edf|anotaciones|particiones|catalogo)\.py', r'dataset/tusz/\1.py'),
            (r'(entorno/rutas\.py: ?)(indice_edf|buscar_edf)', r'dataset/tusz/ficheros.py: \2'),
        ],
    },
}


# ======================================================================================
# Reglas -> funciones que cambian un texto
# ======================================================================================
IMPORT_FROM = re.compile(
    r'^(?P<sangria>[ \t]*)from[ \t]+(?P<modulo>[\w.]+)[ \t]+import[ \t]+'
    r'(?P<nombres>\([^)]*\)|[^\n#]*?)[ \t]*(?P<comentario>#[^\n]*)?$',
    re.MULTILINE)


def _partir_nombres(texto):
    """'(a, b as c,\n d)' -> ['a', 'b as c', 'd']"""
    texto = texto.strip()
    if texto.startswith('('):
        texto = texto[1:-1]
    texto = re.sub(r'#[^\n]*', '', texto)
    return [n.strip() for n in texto.replace('\n', ' ').split(',') if n.strip()]


def _linea_import(sangria, modulo, nombres, comentario=''):
    linea = f'{sangria}from {modulo} import {", ".join(nombres)}'
    if len(linea) > 115 and len(nombres) > 1:   # larga: entre paréntesis, repartida en varias líneas
        cabeza = f'{sangria}from {modulo} import ('
        continuacion = ' ' * len(cabeza)
        lineas, actual = [], cabeza
        for i, n in enumerate(nombres):
            trozo = n + (')' if i == len(nombres) - 1 else ',')
            if actual not in (cabeza, continuacion) and len(actual) + 1 + len(trozo) > 115:
                lineas.append(actual)
                actual = continuacion
            actual += ('' if actual in (cabeza, continuacion) else ' ') + trozo
        linea = '\n'.join(lineas + [actual])
    return linea + (f'  {comentario}' if comentario else '')


def mover_nombres(texto, mover):
    """Reparte los 'from X import ...' según a qué módulo se va cada nombre. Devuelve (texto, cambios)."""
    if not mover:
        return texto, 0
    modulos_origen = {m for m, _ in mover}
    cambios = 0

    def reemplazo(m):
        nonlocal cambios
        modulo = m.group('modulo')
        if modulo not in modulos_origen:
            return m.group(0)
        nombres = _partir_nombres(m.group('nombres'))
        grupos = {}
        for n in nombres:
            base = n.split(' as ')[0].strip()
            grupos.setdefault(mover.get((modulo, base), modulo), []).append(n)
        if list(grupos) == [modulo]:
            return m.group(0)
        cambios += 1
        comentario = m.group('comentario') or ''
        lineas = [_linea_import(m.group('sangria'), destino, ns, comentario if i == 0 else '')
                  for i, (destino, ns) in enumerate(grupos.items())]
        return '\n'.join(lineas)

    return IMPORT_FROM.sub(reemplazo, texto), cambios


def reglas_texto(paso):
    """Reglas que se aplican al código y al texto de los notebooks: nombres y textos."""
    reglas = [(re.compile(rf'(?<![\w.]){re.escape(viejo)}\b'), nuevo)
              for viejo, nuevo in paso.get('nombres', {}).items()]
    reglas += [(re.compile(patron), reemplazo) for patron, reemplazo in paso.get('textos', [])]
    return reglas


def reglas_codigo(paso):
    """Reglas que solo se aplican al código: módulos y rutas entre comillas."""
    reglas = [(re.compile(rf'\b{re.escape(viejo)}\b(?!\.)'), nuevo)
              for viejo, nuevo in paso.get('modulos', {}).items()]
    reglas += [(re.compile(patron), reemplazo) for patron, reemplazo in paso.get('codigo', [])]
    return reglas


def aplicar(texto, reglas):
    """Aplica las reglas en orden. Devuelve el texto nuevo y cuántos cambios ha hecho."""
    total = 0
    for patron, reemplazo in reglas:
        texto, n = patron.subn(reemplazo, texto)
        total += n
    return texto, total


def cambiar_codigo(texto, paso, r_texto, r_codigo):
    """Todas las reglas, en orden, sobre un trozo de código."""
    texto, n1 = mover_nombres(texto, paso.get('mover_nombres', {}))
    texto, n2 = aplicar(texto, r_codigo)
    texto, n3 = aplicar(texto, r_texto)
    return texto, n1 + n2 + n3


# ======================================================================================
# Ficheros
# ======================================================================================
def ficheros_codigo():
    """Notebooks y .py de ALMA, sin .venv, outputs, herramientas/paso_* ni los excluidos."""
    for ruta in sorted(RUTA_ALMA.rglob('*')):
        if ruta.suffix not in ('.py', '.ipynb') or not ruta.is_file():
            continue
        partes = ruta.relative_to(RUTA_ALMA).parts
        if CARPETAS_IGNORADAS & set(partes) or any(p.startswith(PREFIJO_IGNORADO) for p in partes):
            continue
        if ruta.resolve() in EXCLUIDOS:
            continue
        yield ruta


def cambiar_py(ruta, paso, r_texto, r_codigo):
    texto = ruta.read_text(encoding='utf-8')
    nuevo, n = cambiar_codigo(texto, paso, r_texto, r_codigo)
    return texto, nuevo, n


def cambiar_notebook(ruta, paso, r_texto, r_codigo):
    """Cambia el 'source' de cada celda: todas las reglas en las de código; nombres y textos en las de texto."""
    original = ruta.read_text(encoding='utf-8')
    nb = json.loads(original)
    total = 0
    for celda in nb['cells']:
        fuente = ''.join(celda.get('source', []))
        if celda['cell_type'] == 'code':
            nueva, n = cambiar_codigo(fuente, paso, r_texto, r_codigo)
        else:
            nueva, n = aplicar(fuente, r_texto)
        if n:
            celda['source'] = nueva.splitlines(keepends=True)
            total += n
    if not total:
        return original, original, 0
    return original, json.dumps(nb, indent=1, ensure_ascii=False) + '\n', total


def lineas_cambiadas(antes, despues, maximo=4):
    """Unas pocas líneas 'antes -> después' para la simulación."""
    a, d = set(antes.splitlines()), set(despues.splitlines())
    quitadas = [x.strip() for x in antes.splitlines() if x not in d]
    puestas = [y.strip() for y in despues.splitlines() if y not in a]
    return quitadas[:maximo], puestas[:maximo], max(len(quitadas), len(puestas))


# ======================================================================================
# Programa
# ======================================================================================
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--paso', required=True, choices=sorted(PASOS), help='paso de la reorganización')
    parser.add_argument('--aplicar', action='store_true', help='escribir los cambios (sin esto, solo simula)')
    args = parser.parse_args()
    paso = PASOS[args.paso]
    modo = 'APLICANDO' if args.aplicar else 'SIMULACIÓN (no se escribe nada; añade --aplicar)'

    print(f'Paso {args.paso}: {paso["descripcion"]}')
    print(f'Modo: {modo}\nALMA: {RUTA_ALMA}\n')

    r_texto, r_codigo = reglas_texto(paso), reglas_codigo(paso)
    r_json = [(re.compile(p), r) for p, r in paso.get('salidas_json', [])]

    # 1) Código: notebooks y .py
    print('=== Código ===')
    total_ficheros = total_cambios = 0
    for ruta in ficheros_codigo():
        if ruta.suffix == '.py':
            antes, despues, n = cambiar_py(ruta, paso, r_texto, r_codigo)
        else:
            antes, despues, n = cambiar_notebook(ruta, paso, r_texto, r_codigo)
        if not n:
            continue
        total_ficheros += 1
        total_cambios += n
        quitadas, puestas, n_lineas = lineas_cambiadas(antes, despues)
        print(f'\n{ruta.relative_to(RUTA_ALMA)}  ({n} cambios)')
        for x in quitadas:
            print(f'   - {x[:110]}')
        for y in puestas:
            print(f'   + {y[:110]}')
        if n_lineas > len(puestas):
            print(f'   ... y {n_lineas - len(puestas)} líneas más')
        if args.aplicar:
            ruta.write_text(despues, encoding='utf-8', newline='\n')
    print(f'\nCódigo: {total_cambios} cambios en {total_ficheros} ficheros.\n')

    # 2) Salidas: configuracion.json y demás .json guardados en outputs/
    if r_json:
        print('=== Salidas (.json en outputs/) ===')
        total_json = 0
        for ruta in sorted(RUTA_OUTPUTS.rglob('*.json')):
            texto = ruta.read_text(encoding='utf-8')
            nuevo, n = aplicar(texto, r_json)
            if not n:
                continue
            total_json += 1
            print(f'{ruta.relative_to(RUTA_ALMA)}  ({n} rutas)')
            if args.aplicar:
                ruta.write_text(nuevo, encoding='utf-8', newline='\n')
        print(f'\nSalidas: {total_json} ficheros .json con rutas actualizadas.')

        # Aviso: otras salidas que guardan rutas viejas (CSV pequeños). Solo se avisa, no se cambian.
        viejas = re.compile(r'00\.TUSZ|outputs[\\/]fase_0\d[\\/](?!tusz|chbmit|comun)')
        avisos = [r for r in RUTA_OUTPUTS.rglob('*.csv')
                  if r.stat().st_size < 20e6 and viejas.search(r.read_text(encoding='utf-8', errors='ignore'))]
        if avisos:
            print('\n[AVISO] Estos .csv guardan rutas con la estructura vieja (no se cambian; revisar si se usan):')
            for r in avisos:
                print(f'   {r.relative_to(RUTA_ALMA)}')

    if not args.aplicar:
        print('\nNada escrito. Si todo cuadra, repite con --aplicar.')


if __name__ == '__main__':
    sys.exit(main())
