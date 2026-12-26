"""
Reorganizar las fases del TFM: una fase por pieza y el fin de cada fase en el nombre de su carpeta.

Motivo para cambiar: que cambie el reparto de notebooks entre fases o los nombres de las carpetas de fase.

Qué cambia (decidido el 2026-12-10)
===================================
    antes                                   ahora
    fase_01  (exploración)                  fase_01_exploracion
    fase_02  (preparación)                  fase_02_preparacion
    fase_03/01_cargar_clips      F03.01     fase_02_preparacion/07_cargar_clips       F02.07  (común)
    fase_03/06_preentreno_dcrnn  F03.06     fase_02_preparacion/08_preentreno_dcrnn   F02.08  (común)
    fase_03/chbmit   F03.xx.CHB             fase_03_prediccion/chbmit   F03.xx.CHB  (no cambia el código)
    fase_03/tusz     F03.xx.TUSZ            fase_04_deteccion/tusz      F04.xx.TUSZ
    fase_04/tusz     F04.xx.TUSZ            fase_05_clasificacion/tusz  F05.xx.TUSZ
    "Fase 3" en 🏥 TUSZ -> "Fase 4" · "Fase 4" -> "Fase 5" · el antiguo guion 5/6/7 (XAI, memoria, defensa) -> 6/7/8
Las salidas (outputs/) se mueven igual. Los números de los notebooks dentro de cada fase NO cambian
(F03.12.TUSZ pasa a F04.12.TUSZ), salvo los dos comunes que pasan a la Fase 2.

Qué hace
========
1) En el código (celdas de los notebooks, código y texto; y los .py de tfm_comun): cambia las rutas (fase_03/tusz,
   carpeta_corpus(3, ...)...), los códigos de notebook (F03.05.TUSZ...), "Fase N" y los nombres de constantes
   (REQUISITOS_FASE_03_..._TUSZ...). Lo que no puede decidir solo lo deja igual y lo apunta en "POR REVISAR".
2) Sustituye tfm_comun/entorno/rutas.py por herramientas/reorganizacion/rutas_nuevo.py.
3) Mueve carpetas y ficheros: notebooks, sus imágenes (img/) y las salidas (outputs/). En el mismo disco, mover
   una carpeta es instantáneo, aunque tenga 36 GB.
4) Comprueba al final que todas las imágenes que enseñan los notebooks existen en su sitio nuevo.

No toca: las salidas de las celdas (se rehacen al ejecutar), los README y .md (pausados), lo que está en old/,
_to_delete/ o to_delte/, los scripts .py de herramientas/, las guías PDF, ni los .json de outputs (historial).

Uso (desde la carpeta ALMA, con el Python del proyecto; o con doble clic en reorganizar_fases.bat)
=========================================================================================
    .venv\\Scripts\\python herramientas\\reorganizar_fases.py             -> SIMULACIÓN (no escribe nada)
    .venv\\Scripts\\python herramientas\\reorganizar_fases.py --aplicar   -> aplica
    .venv\\Scripts\\python herramientas\\reorganizar_fases.py --deshacer  -> lo deja como estaba
--aplicar se niega si hay algo "POR REVISAR" en CÓDIGO (no en texto): primero hay que resolverlo.
Antes de aplicar: cerrar Jupyter, VS Code y PyCharm (Windows no deja mover carpetas abiertas) y hacer commit en Git.
Al aplicar se guarda una copia de cada fichero de código que cambia y la lista de movimientos en
herramientas/reorganizacion/, para que --deshacer pueda volver atrás (también las salidas, que no están en Git).
"""

import argparse
import ast
import json
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

RUTA_ALMA = Path(__file__).resolve().parents[1]
RUTA_OUTPUTS = RUTA_ALMA / 'outputs'
RUTA_TRABAJO = RUTA_ALMA / 'herramientas' / 'reorganizacion'
RUTA_COPIAS = RUTA_TRABAJO / 'copia_textos'
RUTA_MOVIMIENTOS = RUTA_TRABAJO / 'movimientos_hechos.json'
RUTA_RUTAS = RUTA_ALMA / 'tfm_comun' / 'entorno' / 'rutas.py'
RUTA_RUTAS_NUEVO = RUTA_TRABAJO / 'rutas_nuevo.py'

# ======================================================================================
# 1) El plan
# ======================================================================================
NUEVO = {1: 'fase_01_exploracion', 2: 'fase_02_preparacion', 3: 'fase_03_prediccion',
         4: 'fase_04_deteccion', 5: 'fase_05_clasificacion'}

# Los dos notebooks comunes que pasan de la Fase 3 a la Fase 2
COMUNES = {
    '01_cargar_clips': ('07_cargar_clips', '01', '07'),           # nombre nuevo, número viejo, número nuevo
    '06_preentreno_dcrnn': ('08_preentreno_dcrnn', '06', '08'),
}
# Sus imágenes propias cambian de número (las de concepto, como_leer_un_clip.png..., se quedan igual)
IMAGENES_COMUNES = {
    'portada_notebook_01': 'portada_notebook_07', 'mapa_notebook_01': 'mapa_notebook_07',
    'resumen_notebook_01': 'resumen_notebook_07', 'historia_fase_03_nb01': 'historia_fase_02_nb07',
    'portada_notebook_06': 'portada_notebook_08', 'mapa_notebook_06': 'mapa_notebook_08',
    'resumen_notebook_06': 'resumen_notebook_08', 'historia_fase_03_nb06': 'historia_fase_02_nb08',
}
# Frases fijas de los dos comunes (antes de las reglas generales)
FRASES_COMUNES = [
    ('Fase 3 · notebook 1', 'Fase 2 · notebook 7'),
    ('Fase 3 · notebook común 6', 'Fase 2 · notebook común 8'),
    ('La historia de la Fase 3', 'La historia de la Fase 2'),
]
# Constantes con nombre propio que cambian de fase
CONSTANTES_FIJAS = {
    'REQUISITOS_FASE_03_CLIPS': 'REQUISITOS_FASE_02_CLIPS',
    'REQUISITOS_FASE_03_PREENTRENO': 'REQUISITOS_FASE_02_PREENTRENO',
}

CARPETAS_IGNORADAS = {'.venv', '.idea', '.claude', '.git', 'outputs', '__pycache__', '.ipynb_checkpoints',
                      'old', '_to_delete', 'to_delte', 'reorganizacion'}


def movimientos():
    """Lista ordenada de (origen, destino) relativos a ALMA. '?' delante: opcional (si no existe, no pasa nada)."""
    m = []
    # Notebooks
    m.append(('fase_01', NUEVO[1]))
    m.append(('fase_02', NUEVO[2]))
    for viejo, (nuevo, _, _) in COMUNES.items():
        m.append((f'fase_03/{viejo}.ipynb', f'{NUEVO[2]}/{nuevo}.ipynb'))
    for img_viejo in sorted(imagenes_de_comunes()):
        stem, ext = img_viejo.rsplit('.', 1)
        m.append((f'fase_03/img/{img_viejo}', f'{NUEVO[2]}/img/{IMAGENES_COMUNES.get(stem, stem)}.{ext}'))
        svg = f'fase_03/img/{stem}.svg'
        if ext == 'png' and (RUTA_ALMA / svg).exists():
            m.append((svg, f'{NUEVO[2]}/img/{IMAGENES_COMUNES.get(stem, stem)}.svg'))
    m.append(('?fase_03/chbmit', f'{NUEVO[3]}/chbmit'))
    m.append(('?fase_03/old', f'{NUEVO[3]}/old'))
    m.append(('?fase_03/tusz', f'{NUEVO[4]}/tusz'))
    m.append(('?fase_03', f'{NUEVO[3]}/_to_delete/raiz_fase_03'))        # lo que quede (img repetidas...)
    m.append(('?fase_04/tusz', f'{NUEVO[5]}/tusz'))
    m.append(('?fase_04', f'{NUEVO[5]}/_to_delete/raiz_fase_04'))
    # Salidas
    m.append(('outputs/fase_01', f'outputs/{NUEVO[1]}'))
    m.append(('outputs/fase_02', f'outputs/{NUEVO[2]}'))
    for viejo, (nuevo, _, _) in COMUNES.items():
        m.append((f'?outputs/fase_03/{viejo}', f'outputs/{NUEVO[2]}/comun/{nuevo}'))
    m.append(('?outputs/fase_03/chbmit', f'outputs/{NUEVO[3]}/chbmit'))
    m.append(('?outputs/fase_03/tusz', f'outputs/{NUEVO[4]}/tusz'))
    m.append(('?outputs/fase_03', f'outputs/{NUEVO[3]}/_to_delete/raiz_fase_03'))
    m.append(('?outputs/fase_04/tusz', f'outputs/{NUEVO[5]}/tusz'))
    m.append(('?outputs/fase_04', f'outputs/{NUEVO[5]}/_to_delete/raiz_fase_04'))
    return m


REF_IMAGEN = re.compile(r'(?:\]\(|src=["\'])((?:\.\./)*img/[\w\-.]+)')


def imagenes_de_comunes():
    """Imágenes de fase_03/img/ que enseñan los dos notebooks comunes."""
    salida = set()
    for viejo in COMUNES:
        ruta = RUTA_ALMA / 'fase_03' / f'{viejo}.ipynb'
        if ruta.exists():
            for celda in leer_notebook(ruta)['cells']:
                for ref in REF_IMAGEN.findall(''.join(celda.get('source', []))):
                    if ref.startswith('img/'):
                        salida.add(ref[4:])
    return salida


# ======================================================================================
# 2) Leer y escribir
# ======================================================================================
def leer_texto(ruta):
    """El texto tal cual (sin convertir \\r\\n en \\n), para escribirlo igual."""
    with open(ruta, encoding='utf-8', newline='') as f:
        return f.read()


def escribir_texto(ruta, texto):
    with open(ruta, 'w', encoding='utf-8', newline='') as f:
        f.write(texto)


def leer_notebook(ruta):
    return json.loads(leer_texto(ruta))


def escribir_notebook(ruta, nb, original):
    """Con el mismo formato que tenía (indent=1, como lo guarda Jupyter; y sus mismos saltos de línea)."""
    base = original.replace('\r\n', '\n')
    ascii_ = json.dumps(json.loads(base), indent=1, ensure_ascii=True) + '\n' == base
    texto = json.dumps(nb, indent=1, ensure_ascii=ascii_) + '\n'
    if '\r\n' in original:
        texto = texto.replace('\n', '\r\n')
    escribir_texto(ruta, texto)


def ficheros_codigo():
    """Notebooks y .py que se revisan (sin outputs, .venv, old/, _to_delete/ ni los scripts de herramientas/)."""
    for ruta in sorted(RUTA_ALMA.rglob('*')):
        if not ruta.is_file() or ruta.suffix not in ('.ipynb', '.py'):
            continue
        relativa = ruta.relative_to(RUTA_ALMA)
        if CARPETAS_IGNORADAS & set(relativa.parts[:-1]):
            continue
        if relativa.parts[0] == 'herramientas' and ruta.suffix == '.py':
            continue
        if ruta == RUTA_RUTAS:
            continue                                  # se sustituye entero por rutas_nuevo.py
        yield ruta


def contexto(relativa):
    """Corpus de un fichero: 'tusz', 'chbmit' o 'comun' (no se sabe: código común o de los dos)."""
    partes = relativa.parts
    nombre = relativa.name.lower()
    if 'tusz' in nombre and 'chbmit' in nombre:
        return 'comun'                                # p. ej. comparativa/01_comparativa_tusz_chbmit.ipynb
    if 'tusz' in partes or nombre.endswith('_tusz.ipynb') or nombre.endswith('_tusz.py'):
        return 'tusz'
    if 'chbmit' in partes or 'chbmit' in nombre:
        return 'chbmit'
    if partes[0] == 'tfm_comun' and len(partes) > 2:
        if partes[1] in ('deteccion', 'clasificacion'):
            return 'tusz'
        if partes[1] == 'red' and partes[2] == 'por_nino':
            return 'chbmit'
    return 'comun'


def lineas_texto_py(texto):
    """Números de línea (desde 1) de un .py que son docstrings o comentarios (texto, no código)."""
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


# ======================================================================================
# 3) Las reglas de texto
# ======================================================================================
PISTA_TUSZ = re.compile(r'TUSZ|🏥|tusz')
PISTA_CHB = re.compile(r'CHB|🧒|chbmit|niñ[oa]')


def pista_linea(linea):
    """'tusz' / 'chbmit' si la línea lo dice claro; None si no dice nada o dice los dos."""
    t, c = bool(PISTA_TUSZ.search(linea)), bool(PISTA_CHB.search(linea))
    return 'tusz' if t and not c else 'chbmit' if c and not t else None


# a) Rutas: fase_03, fase_03/tusz, 'fase_03' / '06_preentreno_dcrnn', fase_03\tusz...
_SEP = r"""(?:/|\\\\|\\|'\s*/\s*'|"\s*/\s*"|'\s*,\s*')"""
PATRON_RUTA = re.compile(rf'\bfase_0([1-4])\b(?:(?P<sep>{_SEP})(?P<sig>[A-Za-z0-9_]+)(?P<ext>\.ipynb)?)?')


def regla_ruta(m, ctx, linea):
    """Devuelve el texto nuevo o None (por revisar)."""
    fase, sep, sig, ext = int(m.group(1)), m.group('sep'), m.group('sig'), m.group('ext') or ''
    resto = f'{sep}{sig}{ext}' if sig else ''
    if fase in (1, 2):
        return NUEVO[fase] + resto
    if fase == 4:
        return NUEVO[5] + resto
    # fase 3
    if sig == 'tusz':
        return NUEVO[4] + resto
    if sig in ('chbmit', 'old'):
        return NUEVO[3] + resto
    if ext and sig not in COMUNES:
        return ('texto', None)            # 'fase_03/02_linea_base.ipynb' en un mensaje: un notebook antiguo
    if sig in COMUNES:
        nuevo = COMUNES[sig][0]
        return f'{NUEVO[2]}{sep}{nuevo}{ext}' if ext else f'{NUEVO[2]}{sep}comun{sep}{nuevo}'
    if sig is None:
        if ctx == 'comun_movido':
            return NUEVO[2]
        quien = ctx if ctx not in ('comun', 'comun_movido') else pista_linea(linea)
        return {'tusz': NUEVO[4], 'chbmit': NUEVO[3]}.get(quien)
    return None


# b) Llamadas con número de fase: carpeta_corpus(3, CORPUS), carpeta_notebooks(4, 'tusz')
PATRON_LLAMADA = re.compile(r"\b(carpeta_corpus|carpeta_notebooks)\(\s*([1-5])\s*,\s*([^()]+?)\s*\)")


def corpus_argumento(arg, ctx):
    a = arg.strip().strip('\'"')
    if a in ('tusz', 'CORPUS_TUSZ'):
        return 'tusz'
    if a in ('chbmit', 'CORPUS_CHBMIT'):
        return 'chbmit'
    return ctx if ctx not in ('comun', 'comun_movido') else None


def regla_llamada(m, ctx, linea):
    funcion, fase, arg = m.group(1), int(m.group(2)), m.group(3)
    if fase in (1, 2):
        return m.group(0)
    if fase == 4:
        return f'{funcion}(5, {arg})'
    quien = corpus_argumento(arg, ctx)
    if quien == 'tusz':
        return f'{funcion}(4, {arg})'
    if quien == 'chbmit':
        return m.group(0)
    if funcion == 'carpeta_corpus':
        return f'carpeta_modelos({arg})'          # común: la fase de modelos de cada corpus (rutas.py)
    return None


# c) Códigos de notebook: F03.05, F03.05.TUSZ, F04.09.TUSZ
PATRON_CODIGO = re.compile(r'\bF0([1-7])\.(\d{2})([a-z]?)(?:\.(TUSZ|CHB))?\b')


def regla_codigo(m, ctx, linea):
    fase, num, letra, suf = int(m.group(1)), m.group(2), m.group(3), m.group(4)
    sufijo = f'.{suf}' if suf else ''
    if fase in (1, 2) or fase > 4:
        return m.group(0)
    if fase == 4:
        return f'F05.{num}{letra}{sufijo}'               # F04 solo existió para la clasificación (🏥 TUSZ)
    # fase 3
    if suf == 'TUSZ':
        return f'F04.{num}{letra}{sufijo}'
    if suf == 'CHB':
        return m.group(0)
    if num == '01' and not letra:
        return 'F02.07'
    quien = ctx if ctx not in ('comun', 'comun_movido') else pista_linea(linea)
    if num == '06' and not letra:
        bajo = linea.lower()
        if 'preentren' in bajo or 'codificador' in bajo:
            return 'F02.08'
        if quien == 'chbmit':
            return 'F02.08'                              # 🧒 CHB-MIT no tiene un F03.06 propio
        if quien == 'tusz' and 'continuo' in bajo:
            return 'F04.06'
        return None
    if quien == 'tusz':
        return f'F04.{num}{letra}'
    if quien == 'chbmit':
        return m.group(0)
    return None


# d) "Fase N" escrito en texto
PATRON_FASE = re.compile(r'\b([Ff]ase|FASE) ([3-7])\b')


def regla_fase(m, ctx, linea):
    palabra, n = m.group(1), int(m.group(2))
    if n >= 4:
        return f'{palabra} {n + 1}'           # 4 clasificación -> 5; guion antiguo 5/6/7 -> 6/7/8
    quien = ctx if ctx not in ('comun', 'comun_movido') else pista_linea(linea)
    if quien == 'tusz':
        return f'{palabra} 4'
    if quien == 'chbmit':
        return m.group(0)
    return None


# d2) "Fases 3 y 4"
PATRON_FASES = re.compile(r'\b([Ff]ases|FASES) ([3-7]) y ([3-7])\b')


def _fase_nueva(n, ctx, linea):
    if n >= 4:
        return n + 1
    quien = ctx if ctx not in ('comun', 'comun_movido') else pista_linea(linea)
    return {'tusz': 4, 'chbmit': 3}.get(quien)


def regla_fases(m, ctx, linea):
    a, b = _fase_nueva(int(m.group(2)), ctx, linea), _fase_nueva(int(m.group(3)), ctx, linea)
    if a is None or b is None:
        return ('texto', None)
    return f'{m.group(1)} {a} y {b}'


# e) Constantes con la fase en el nombre: REQUISITOS_FASE_03_CONTINUO_TUSZ, RUTA_OUTPUTS_FASE_03_TUSZ
PATRON_CONSTANTE = re.compile(r'\b[A-Z][A-Z0-9_]*FASE_0[34][A-Z0-9_]*\b')


def regla_constante(m, ctx, linea):
    nombre = m.group(0)
    if nombre in CONSTANTES_FIJAS:
        return CONSTANTES_FIJAS[nombre]
    if 'FASE_04' in nombre:
        return nombre.replace('FASE_04', 'FASE_05', 1)
    if 'TUSZ' in nombre:
        return nombre.replace('FASE_03', 'FASE_04', 1)
    return nombre                                       # FASE_03 de 🧒 CHB-MIT o común: se queda


# f) Nombres de los dos notebooks comunes (carpetas de salida, mensajes)
PATRON_COMUN = re.compile(r'\b(' + '|'.join(COMUNES) + r')\b')
PATRON_IMG_COMUN = re.compile(r'\b(' + '|'.join(IMAGENES_COMUNES) + r')\b')

# g) Cosas que el script no sabe cambiar: avisa siempre
#    Bloquean: rutas que se construyen con la fase dentro, o llamadas que no sé leer
PATRON_AVISO = re.compile(r"""fase_\{|fase_0\{"""
                          r"""|carpeta_(?:corpus|notebooks)\(\s*[345]\s*,[^)]*\(""")      # argumento con paréntesis
#    No bloquean (rutas.py avisa si se pide una fase que un corpus no tiene): fase en variable
PATRON_AVISO_TEXTO = re.compile(r"""carpeta_(?:corpus|notebooks)\(\s*(?:[a-zA-Z_]|fase=)""")

# h) Imágenes que un notebook busca en ../img/ y que se van con los comunes a fase_02_preparacion/img/
PATRON_IMG_FUERA = re.compile(r'\.\./img/([\w\-]+)\.(png|svg)')

REGLAS_QUE_BLOQUEAN = {'ruta', 'llamada', 'aviso'}
REGLAS = [('ruta', PATRON_RUTA, regla_ruta), ('llamada', PATRON_LLAMADA, regla_llamada),
          ('codigo', PATRON_CODIGO, regla_codigo), ('fases', PATRON_FASES, regla_fases), ('fase', PATRON_FASE, regla_fase),
          ('constante', PATRON_CONSTANTE, regla_constante)]


def cambiar_linea(linea, ctx, comun_movido=None):
    """(línea nueva, [(regla, texto)] por revisar). comun_movido: nombre del notebook común que se mueve, o None."""
    revisar = []
    if comun_movido:
        for viejo, nuevo in FRASES_COMUNES:
            linea = linea.replace(viejo, nuevo)
        linea = PATRON_IMG_COMUN.sub(lambda m: IMAGENES_COMUNES[m.group(1)], linea)
        _, num_viejo, num_nuevo = COMUNES[comun_movido]
        linea = re.sub(rf'\bF03\.{num_viejo}\b(?!\.)', f'F02.{num_nuevo}', linea)     # se nombra a sí mismo
    original = linea
    for nombre, patron, regla in REGLAS:
        def sustituir(m):
            nuevo = regla(m, ctx, original)
            if nuevo is None or isinstance(nuevo, tuple):
                revisar.append((nombre if nuevo is None else 'texto', m.group(0)))
                return m.group(0)
            return nuevo
        linea = patron.sub(sustituir, linea)
    linea = PATRON_COMUN.sub(lambda m: COMUNES[m.group(1)][0], linea)
    linea = PATRON_IMG_FUERA.sub(imagen_fuera, linea)
    for m in PATRON_AVISO.finditer(linea):
        revisar.append(('aviso', m.group(0)))
    for m in PATRON_AVISO_TEXTO.finditer(linea):
        revisar.append(('texto', m.group(0)))
    return linea, revisar


_IMAGENES_MOVIDAS = None


def imagen_fuera(m):
    """'../img/x.png' de un notebook de fase_03/<corpus>/ -> '../../fase_02_preparacion/img/x.png' si x se mueve."""
    global _IMAGENES_MOVIDAS
    if _IMAGENES_MOVIDAS is None:
        _IMAGENES_MOVIDAS = {n.rsplit('.', 1)[0] for n in imagenes_de_comunes()}
    stem, ext = m.group(1), m.group(2)
    if stem not in _IMAGENES_MOVIDAS:
        return m.group(0)
    return f'../../{NUEVO[2]}/img/{IMAGENES_COMUNES.get(stem, stem)}.{ext}'


IMPORT_RUTAS = re.compile(r'^(\s*from tfm_comun\.entorno\.rutas import )(\(?)(.*)$')


def anadir_import_modelos(texto):
    """Añade carpeta_modelos al 'from tfm_comun.entorno.rutas import ...'. Devuelve (texto, hecho)."""
    if 'carpeta_modelos(' not in texto or re.search(r'import[^\n]*\bcarpeta_modelos\b', texto) \
            or re.search(r'\brutas\.carpeta_modelos\(', texto):
        return texto, True
    lineas = texto.split('\n')
    for i, linea in enumerate(lineas):
        m = IMPORT_RUTAS.match(linea)
        if m and 'carpeta_corpus' in texto:
            cabeza, parentesis, resto = m.groups()
            lineas[i] = f'{cabeza}{parentesis}carpeta_modelos, {resto}' if parentesis or not resto.endswith('\\') \
                else linea
            return '\n'.join(lineas), lineas[i] != linea
    return texto, False


# ======================================================================================
# 4) Recorrer el código
# ======================================================================================
def revisar_fichero(ruta):
    """Cambios de un fichero: (nuevo contenido o None, [(nº, tipo, antes, después)], [(nº, tipo, línea, motivos, bloquea)])."""
    relativa = ruta.relative_to(RUTA_ALMA)
    ctx = contexto(relativa)
    movido = relativa.stem if (relativa.parts[0] == 'fase_03' and relativa.stem in COMUNES) else None
    if movido:
        ctx = 'comun_movido'
    cambios, revisiones = [], []

    def tratar(texto, tipo, es_texto_linea):
        salida = []
        for i, linea in enumerate(texto.split('\n'), 1):
            nueva, revisar = cambiar_linea(linea, ctx, movido)
            if nueva != linea:
                cambios.append((i, tipo, linea, nueva))
            if revisar:
                # Solo bloquea lo que cambia el funcionamiento: rutas y llamadas en código (no textos ni mensajes)
                bloquea = not es_texto_linea(i, linea) and any(r in REGLAS_QUE_BLOQUEAN for r, _ in revisar)
                motivos = [f'{r}: "{t}"' for r, t in revisar]
                revisiones.append((i, tipo, linea, motivos, bloquea))
            salida.append(nueva)
        return '\n'.join(salida)

    original = leer_texto(ruta)
    if ruta.suffix == '.py':
        texto_py = lineas_texto_py(original)
        nuevo = tratar(original, 'py', lambda i, l: i in texto_py)
        nuevo, hecho = anadir_import_modelos(nuevo)
        if not hecho:
            revisiones.append((0, 'py', '(import)', ['falta importar carpeta_modelos de tfm_comun.entorno.rutas'], True))
        elif nuevo != original and 'carpeta_modelos, ' in nuevo and 'carpeta_modelos, ' not in original:
            cambios.append((0, 'py', '(import de rutas)', 'se añade carpeta_modelos'))
        return (nuevo if nuevo != original else None), cambios, revisiones, ctx

    nb = json.loads(original)
    hubo = False
    for n, celda in enumerate(nb['cells'], 1):
        fuente = ''.join(celda.get('source', []))
        tipo = f'celda {n} ({"código" if celda["cell_type"] == "code" else "texto"})'
        es_codigo = celda['cell_type'] == 'code'
        nuevo = tratar(fuente, tipo, (lambda i, l: l.strip().startswith('#')) if es_codigo else (lambda i, l: True))
        if nuevo != fuente:
            celda['source'] = nuevo.splitlines(keepends=True)
            hubo = True
    todo = '\n'.join(''.join(c.get('source', [])) for c in nb['cells'])
    if 'carpeta_modelos(' in todo:
        for celda in nb['cells']:
            if celda['cell_type'] == 'code':
                fuente = ''.join(celda.get('source', []))
                nuevo, hecho = anadir_import_modelos(fuente)
                if nuevo != fuente:
                    celda['source'] = nuevo.splitlines(keepends=True)
                    cambios.append((0, 'notebook', '(import de rutas)', 'se añade carpeta_modelos'))
                    break
        else:
            if not re.search(r'import[^\n]*\bcarpeta_modelos\b', todo):
                revisiones.append((0, 'notebook', '(import)', ['falta importar carpeta_modelos'], True))
    return (nb if hubo else None), cambios, revisiones, ctx


# ======================================================================================
# 5) Comprobaciones
# ======================================================================================
def comprobar_movimientos(plan):
    """(lista de (origen, destino, existe_origen)), errores."""
    filas, errores = [], []
    for origen, destino in plan:
        opcional = origen.startswith('?')
        origen = origen.lstrip('?')
        existe = (RUTA_ALMA / origen).exists()
        filas.append((origen, destino, existe, opcional))
        if not existe and not opcional:
            errores.append(f'No existe {origen}')
        if (RUTA_ALMA / destino).exists():
            errores.append(f'Ya existe {destino}: ¿se aplicó antes la reorganización?')
        for nuevo, viejo in [(NUEVO[1], 'fase_01'), (NUEVO[2], 'fase_02')]:
            for raiz in ('', 'outputs/'):
                if destino.startswith(raiz + nuevo + '/'):
                    equivalente = raiz + viejo + destino[len(raiz + nuevo):]
                    if (RUTA_ALMA / equivalente).exists():
                        errores.append(f'{destino} chocaría con {equivalente}, que ya existe')
    return filas, errores


def comprobar_imagenes_despues():
    """Imágenes que enseñan los notebooks de las fases nuevas y no están en disco."""
    faltan = []
    for carpeta in NUEVO.values():
        for ruta in sorted((RUTA_ALMA / carpeta).rglob('*.ipynb')):
            relativa = ruta.relative_to(RUTA_ALMA)
            if CARPETAS_IGNORADAS & set(relativa.parts[:-1]):
                continue
            for celda in leer_notebook(ruta)['cells']:
                for ref in REF_IMAGEN.findall(''.join(celda.get('source', []))):
                    if not (ruta.parent / ref).exists():
                        faltan.append(f'{relativa}: {ref}')
    return faltan


# ======================================================================================
# 6) Programa
# ======================================================================================
def tabla_equivalencias():
    """Una fila por notebook: código viejo -> código nuevo y carpeta nueva."""
    filas = []
    for carpeta, fase in [('fase_03', 3), ('fase_04', 4)]:
        for ruta in sorted((RUTA_ALMA / carpeta).rglob('*.ipynb')):
            relativa = ruta.relative_to(RUTA_ALMA)
            if CARPETAS_IGNORADAS & set(relativa.parts[:-1]):
                continue
            num = relativa.stem[:2]
            if relativa.stem in COMUNES:
                filas.append((f'F03.{num}', f'F02.{COMUNES[relativa.stem][2]}',
                              f'{NUEVO[2]}/{COMUNES[relativa.stem][0]}.ipynb'))
            elif 'tusz' in relativa.parts:
                nueva = 4 if fase == 3 else 5
                filas.append((f'F0{fase}.{num}.TUSZ', f'F0{nueva}.{num}.TUSZ',
                              f'{NUEVO[nueva]}/tusz/{relativa.name}'))
            elif 'chbmit' in relativa.parts:
                filas.append((f'F03.{num}.CHB', f'F03.{num}.CHB', f'{NUEVO[3]}/chbmit/{relativa.name}'))
    return filas


def corto(texto, n=170, desde=0):
    texto = texto.rstrip('\r')
    if len(texto) <= n:
        return texto.strip()
    desde = max(0, min(desde - 40, len(texto) - n))
    return ('…' if desde else '') + texto[desde:desde + n].strip() + ('…' if desde + n < len(texto) else '')


def primera_diferencia(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return min(len(a), len(b))


def simular_o_aplicar(aplicar, forzar):
    print(f'Modo: {"APLICANDO" if aplicar else "SIMULACIÓN (no se escribe nada; añade --aplicar)"}')
    print(f'ALMA: {RUTA_ALMA}\n')
    if RUTA_MOVIMIENTOS.exists():
        print('[ERROR] Ya hay una reorganización aplicada (herramientas/reorganizacion/movimientos_hechos.json).')
        print('        Si quieres repetirla, primero --deshacer.')
        return 1
    if not RUTA_RUTAS_NUEVO.exists():
        print(f'[ERROR] Falta {RUTA_RUTAS_NUEVO.relative_to(RUTA_ALMA)}')
        return 1

    # 1) Equivalencias
    print('=' * 100)
    print('1) EQUIVALENCIAS DE NOTEBOOKS (los de las Fases 1 y 2 no cambian de código)')
    print('=' * 100)
    for viejo, nuevo, donde in tabla_equivalencias():
        print(f'   {viejo:<12} -> {nuevo:<12} {donde}')

    # 2) Movimientos
    plan = movimientos()
    filas, errores = comprobar_movimientos(plan)
    print('\n' + '=' * 100)
    print('2) MOVIMIENTOS (en este orden)')
    print('=' * 100)
    for origen, destino, existe, opcional in filas:
        estado = '' if existe else ('   (no existe: se salta)' if opcional else '   ❌ NO EXISTE')
        print(f'   {origen}  ->  {destino}{estado}')

    # 3) Código
    resultados = []
    for ruta in ficheros_codigo():
        nuevo, cambios, revisiones, ctx = revisar_fichero(ruta)
        if cambios or revisiones:
            resultados.append((ruta, nuevo, cambios, revisiones, ctx))
    n_cambios = sum(len(r[2]) for r in resultados)
    print('\n' + '=' * 100)
    print(f'3) CAMBIOS EN EL CÓDIGO: {sum(1 for r in resultados if r[1] is not None)} ficheros, {n_cambios} líneas')
    print('   + tfm_comun/entorno/rutas.py se sustituye por herramientas/reorganizacion/rutas_nuevo.py')
    print('=' * 100)
    por_regla = Counter()
    for ruta, nuevo, cambios, _, ctx in resultados:
        if not cambios:
            continue
        print(f'\n--- {ruta.relative_to(RUTA_ALMA)}   [corpus: {ctx}]')
        for i, tipo, antes, despues in cambios:
            print(f'   {tipo}, línea {i}')
            d = primera_diferencia(antes, despues)
            print(f'      antes:   {corto(antes, desde=d)}')
            print(f'      después: {corto(despues, desde=d)}')

    # 4) Por revisar
    bloqueantes = [(r[0], *x) for r in resultados for x in r[3] if x[4]]
    texto = [(r[0], *x) for r in resultados for x in r[3] if not x[4]]
    print('\n' + '=' * 100)
    print(f'4) POR REVISAR: {len(bloqueantes)} en CÓDIGO (impiden aplicar) y {len(texto)} en texto (se quedan igual)')
    print('=' * 100)
    for titulo, lista in [('EN CÓDIGO', bloqueantes), ('EN TEXTO', texto)]:
        if not lista:
            continue
        print(f'\n   {titulo}:')
        actual = None
        for ruta, i, tipo, linea, motivos, _ in lista:
            if ruta != actual:
                print(f'\n   --- {ruta.relative_to(RUTA_ALMA)}')
                actual = ruta
            print(f'      {tipo}, línea {i}: {", ".join(motivos)}')
            print(f'         {corto(linea)}')

    # 4b) Imágenes que se buscan fuera de la carpeta del notebook (pueden romperse al mover)
    fuera = []
    for ruta in sorted(RUTA_ALMA.glob('fase_0*/**/*.ipynb')):
        relativa = ruta.relative_to(RUTA_ALMA)
        if CARPETAS_IGNORADAS & set(relativa.parts[:-1]):
            continue
        for celda in leer_notebook(ruta)['cells']:
            for ref in REF_IMAGEN.findall(''.join(celda.get('source', []))):
                if ref.startswith('../'):
                    fuera.append(f'{relativa}: {ref}')
    if fuera:
        print('\n   Imágenes con ../img/ (mirar que sigan existiendo tras mover):')
        for f in fuera:
            print(f'      {f}')

    # 5) Lo que no se toca
    md = [p.relative_to(RUTA_ALMA) for p in sorted(RUTA_ALMA.glob('fase_0*/**/*.md'))
          if not CARPETAS_IGNORADAS & set(p.relative_to(RUTA_ALMA).parts)]
    print('\n' + '=' * 100)
    print('5) NO SE TOCAN (se mueven con su carpeta, pero su texto se queda igual)')
    print('=' * 100)
    print('   README y .md: ' + (', '.join(str(p) for p in md) or 'ninguno'))
    print('   Imágenes explicativas: siguen diciendo "Fase 3" o F03.xx hasta que se rehagan.')
    print('   Salidas de las celdas: se actualizan al volver a ejecutar cada notebook.')

    # 6) Resumen
    print('\n' + '=' * 100)
    print('6) RESUMEN')
    print('=' * 100)
    print(f'   Movimientos: {sum(1 for f in filas if f[2])} · ficheros de código que cambian: '
          f'{sum(1 for r in resultados if r[1] is not None)} · líneas cambiadas: {n_cambios}')
    print(f'   Por revisar en código: {len(bloqueantes)} · en texto: {len(texto)}')
    for e in errores:
        print(f'   ❌ {e}')

    if not aplicar:
        print('\nSIMULACIÓN: no se ha cambiado nada.')
        return 1 if errores else 0
    if errores:
        print('\n[ERROR] No se aplica: corrige antes los ❌ de arriba.')
        return 1
    if bloqueantes and not forzar:
        print('\n[ERROR] No se aplica: hay cosas por revisar en el CÓDIGO (apartado 4). Pásame la simulación.')
        return 1

    # --- Aplicar ---
    # a) Copia de seguridad de todo lo que se va a escribir
    RUTA_COPIAS.mkdir(parents=True, exist_ok=True)
    escribir = [(r[0], r[1]) for r in resultados if r[1] is not None] + [(RUTA_RUTAS, None)]
    for ruta, _ in escribir:
        copia = RUTA_COPIAS / ruta.relative_to(RUTA_ALMA)
        copia.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ruta, copia)
    hechos = {'textos': [str(r.relative_to(RUTA_ALMA)) for r, _ in escribir], 'movimientos': []}
    guardar_hechos(hechos)

    # b) Código
    for ruta, nuevo in escribir:
        if ruta == RUTA_RUTAS:
            shutil.copy2(RUTA_RUTAS_NUEVO, RUTA_RUTAS)
        elif ruta.suffix == '.py':
            escribir_texto(ruta, nuevo)
        else:
            escribir_notebook(ruta, nuevo, leer_texto(ruta))
    print(f'\n✅ Código cambiado ({len(escribir)} ficheros, copia en herramientas/reorganizacion/copia_textos/).')

    # c) Movimientos
    for origen, destino, existe, _ in filas:
        if not (RUTA_ALMA / origen).exists():
            continue
        destino_abs = RUTA_ALMA / destino
        destino_abs.parent.mkdir(parents=True, exist_ok=True)
        try:
            (RUTA_ALMA / origen).rename(destino_abs)
        except OSError as error:
            print(f'\n[ERROR] No pude mover {origen} -> {destino}: {error}')
            print('        ¿Hay algo abierto (Jupyter, VS Code, PyCharm, el explorador)? Ciérralo y ejecuta --deshacer;')
            print('        después ya se puede volver a simular y aplicar.')
            return 1
        hechos['movimientos'].append([origen, destino])
        guardar_hechos(hechos)
        print(f'   movido: {origen} -> {destino}')

    # d) Comprobación final
    faltan = comprobar_imagenes_despues()
    print('\n' + '=' * 100)
    print('COMPROBACIÓN FINAL: imágenes que enseñan los notebooks')
    print('=' * 100)
    if faltan:
        print(f'   ⚠️ No encuentro {len(faltan)} (puede que ya faltaran antes):')
        for f in faltan:
            print(f'      {f}')
    else:
        print('   ✅ Todas en su sitio.')
    print('\n✅ Reorganización aplicada. Para volver atrás: --deshacer')
    return 0


def guardar_hechos(hechos):
    RUTA_TRABAJO.mkdir(parents=True, exist_ok=True)
    RUTA_MOVIMIENTOS.write_text(json.dumps(hechos, indent=1, ensure_ascii=False), encoding='utf-8')


def deshacer():
    """Mueve todo de vuelta (en orden inverso) y restaura el código desde la copia."""
    if not RUTA_MOVIMIENTOS.exists():
        print('No hay nada que deshacer (no existe herramientas/reorganizacion/movimientos_hechos.json).')
        return 0
    hechos = json.loads(RUTA_MOVIMIENTOS.read_text(encoding='utf-8'))
    for origen, destino in reversed(hechos['movimientos']):
        (RUTA_ALMA / origen).parent.mkdir(parents=True, exist_ok=True)
        (RUTA_ALMA / destino).rename(RUTA_ALMA / origen)
        print(f'   vuelto: {destino} -> {origen}')
    # Carpetas nuevas que hayan quedado vacías
    for carpeta in list(NUEVO.values())[2:]:
        for base in (RUTA_ALMA, RUTA_OUTPUTS):
            ruta = base / carpeta
            if ruta.exists():
                for sub in sorted(ruta.rglob('*'), key=lambda p: len(p.parts), reverse=True):
                    if sub.is_dir() and not any(sub.iterdir()):
                        sub.rmdir()
                if not any(ruta.iterdir()):
                    ruta.rmdir()
    for relativa in hechos['textos']:
        shutil.copy2(RUTA_COPIAS / relativa, RUTA_ALMA / relativa)
        print(f'   restaurado: {relativa}')
    RUTA_MOVIMIENTOS.rename(RUTA_TRABAJO / 'movimientos_deshechos.json')
    print('\n✅ Todo como estaba.')
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--aplicar', action='store_true', help='escribir los cambios (sin esto, solo simula)')
    parser.add_argument('--forzar', action='store_true', help='aplicar aunque quede algo por revisar en código')
    parser.add_argument('--deshacer', action='store_true', help='volver a como estaba antes de --aplicar')
    args = parser.parse_args()
    if args.deshacer:
        return deshacer()
    return simular_o_aplicar(args.aplicar, args.forzar)


if __name__ == '__main__':
    sys.exit(main())
