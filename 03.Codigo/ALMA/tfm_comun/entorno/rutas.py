"""
Rutas del proyecto.

Motivo para cambiar: que cambie dónde están los corpus, los notebooks o las salidas.
Las rutas se calculan a partir de la ubicación de este fichero, así que
funcionan igual sea cual sea la carpeta desde la que se abre el notebook.

Una fase por pieza (reorganización del 2026-12-10, herramientas/reorganizar_fases.py):
    Fase 0 · comprobaciones   🏥 TUSZ y 🧒 CHB-MIT   -> fase_00_comprobaciones (notebooks de comprobación y auxiliares)
    Fase 1 · exploración      🏥 TUSZ y 🧒 CHB-MIT   -> fase_01_exploracion
    Fase 2 · preparación      🏥 TUSZ y 🧒 CHB-MIT   -> fase_02_preparacion   (con F02.07 cargar clips y F02.08 preentreno, comunes)
    Fase 3 · predicción       🧒 CHB-MIT             -> fase_03_prediccion
    Fase 4 · detección        🏥 TUSZ                -> fase_04_deteccion
    Fase 5 · clasificación    🏥 TUSZ                -> fase_05_clasificacion
    Fase 6 · explicabilidad   🏥 TUSZ y 🧒 CHB-MIT   -> fase_06_explicabilidad (en qué se fija cada modelo; un notebook por modelo)
    Fase 7 · sistema          🏥 TUSZ y 🧒 CHB-MIT   -> fase_07_sistema        (los tres modelos juntos; notebooks comunes, en la raíz)

Cada fase tiene una carpeta por corpus para los notebooks y la misma estructura para las salidas.
    🏥 TUSZ     -> 'tusz'
    🧒 CHB-MIT  -> 'chbmit'

Estructura:
    D:\\Dani\\TFM IA\\                         <- RUTA_PROYECTO
        00.Corpus\\                            <- RUTA_CORPUS: datos crudos, solo lectura (no subir a GitHub)
            TUSZ\\v2.0.6\\                      <- RUTA_TUSZ
                edf\\                          <- RUTA_EDF
            CHB-MIT\\1.0.0\\                    <- RUTA_CHBMIT: chb01\\ ... chb24\\
        03.Codigo\\ALMA\\                       <- RUTA_ALMA
            tfm_comun\\entorno\\rutas.py                (este fichero)
            fase_0X_<fin>\\tusz\\               <- carpeta_notebooks(X, 'tusz'): notebooks solo de TUSZ
            fase_0X_<fin>\\chbmit\\             <- carpeta_notebooks(X, 'chbmit'): notebooks solo de CHB-MIT
            fase_0X_<fin>\\                     <- carpeta_fase(X): notebooks comunes (parámetro CORPUS), en la raíz
            outputs\\fase_0X_<fin>\\<corpus>\\   <- carpeta_corpus(X, corpus): resultados de la fase para ese corpus
            outputs\\fase_0X_<fin>\\comun\\      <- carpeta_comun(X): resultados de los notebooks comunes
                <notebook>\\figuras\\           <- carpeta_resultados('fase_0X_<fin>/<corpus>/<notebook>')
            outputs\\fase_02_preparacion\\<corpus>\\02_preprocesado\\senales\\   <- ruta_senales(corpus) (~36 GB en TUSZ)
            outputs\\fase_02_preparacion\\<corpus>\\05_adaptador\\clips\\        <- ruta_clips(corpus) (~GB)
            outputs\\comun\\modelos_cabeza\\     <- RUTA_MODELOS_CABEZA: modelos directos guardados (senal/fuentes.py)

Cómo usarlo:
    - Notebook de un solo corpus: las constantes con el corpus en el nombre (RUTA_OUTPUTS_FASE_04_TUSZ,
      RUTA_SENALES_TUSZ, RUTA_OUTPUTS_FASE_03_CHBMIT...). Así se ve a simple vista con qué corpus trabaja.
    - Notebook común (parámetro CORPUS): las funciones (carpeta_corpus(2, CORPUS), ruta_senales(CORPUS)...).
    - Código común que sirve a los modelos de los dos corpus: carpeta_modelos(corpus)
      (🧒 CHB-MIT -> Fase 3 · predicción, 🏥 TUSZ -> Fase 4 · detección).
"""

from pathlib import Path

RUTA_ALMA = Path(__file__).resolve().parents[2]   # tfm_comun/entorno/rutas.py -> ALMA
RUTA_PROYECTO = RUTA_ALMA.parents[1]
RUTA_OUTPUTS = RUTA_ALMA / 'outputs'

# Corpus (datos crudos): un dataset por carpeta, con su versión. Nunca se escribe dentro
RUTA_CORPUS = RUTA_PROYECTO / '00.Corpus'
RUTA_TUSZ = RUTA_CORPUS / 'TUSZ' / 'v2.0.6'
RUTA_EDF = RUTA_TUSZ / 'edf'
RUTA_CHBMIT = RUTA_CORPUS / 'CHB-MIT' / '1.0.0'

# Nombre de cada corpus en las carpetas de notebooks y de salidas
CORPUS_TUSZ = 'tusz'
CORPUS_CHBMIT = 'chbmit'
CORPUS_DISPONIBLES = [CORPUS_TUSZ, CORPUS_CHBMIT]
CARPETA_COMUN = 'comun'   # notebooks comunes (parámetro CORPUS); no es un corpus

# Las fases: número -> carpeta (el nombre dice para qué es la fase)
NOMBRES_FASE = {
    0: 'fase_00_comprobaciones',
    1: 'fase_01_exploracion',
    2: 'fase_02_preparacion',
    3: 'fase_03_prediccion',
    4: 'fase_04_deteccion',
    5: 'fase_05_clasificacion',
    6: 'fase_06_explicabilidad',
    7: 'fase_07_sistema',
}
# Qué corpus tiene cada fase
CORPUS_POR_FASE = {
    0: [CORPUS_TUSZ, CORPUS_CHBMIT],
    1: [CORPUS_TUSZ, CORPUS_CHBMIT],
    2: [CORPUS_TUSZ, CORPUS_CHBMIT],
    3: [CORPUS_CHBMIT],
    4: [CORPUS_TUSZ],
    5: [CORPUS_TUSZ],
    6: [CORPUS_TUSZ, CORPUS_CHBMIT],
    7: [CORPUS_TUSZ, CORPUS_CHBMIT],
}
# La fase de los modelos de cada corpus: 🧒 CHB-MIT predice (Fase 3), 🏥 TUSZ detecta (Fase 4)
FASE_MODELOS = {CORPUS_CHBMIT: 3, CORPUS_TUSZ: 4}


def _comprobar_fase(fase):
    assert fase in NOMBRES_FASE, f'Fase {fase!r} desconocida. Usa una de {list(NOMBRES_FASE)}.'


def _comprobar_corpus(corpus, fase=None, admite_comun=False):
    validos = CORPUS_DISPONIBLES + ([CARPETA_COMUN] if admite_comun else [])
    assert corpus in validos, f'Corpus {corpus!r} desconocido. Usa uno de {validos}.'
    if fase is not None and corpus != CARPETA_COMUN:
        assert corpus in CORPUS_POR_FASE[fase], (
            f'La Fase {fase} ({NOMBRES_FASE[fase]}) no tiene el corpus {corpus!r}: tiene {CORPUS_POR_FASE[fase]}. '
            f'Desde la reorganización del 2026-12-10, 🏥 TUSZ detecta en la Fase 4 y clasifica en la Fase 5, '
            f'y 🧒 CHB-MIT predice en la Fase 3.')


def carpeta_fase(fase):
    """Carpeta de los notebooks de una fase (los comunes van en su raíz).

    Ejemplo: carpeta_fase(4) -> ALMA/fase_04_deteccion
    """
    _comprobar_fase(fase)
    return RUTA_ALMA / NOMBRES_FASE[fase]


def carpeta_notebooks(fase, corpus):
    """Carpeta de los notebooks de una fase para un corpus ('tusz', 'chbmit') o la raíz de la fase ('comun').

    Ejemplo: carpeta_notebooks(1, 'tusz') -> ALMA/fase_01_exploracion/tusz
    """
    _comprobar_fase(fase)
    _comprobar_corpus(corpus, fase, admite_comun=True)
    return carpeta_fase(fase) if corpus == CARPETA_COMUN else carpeta_fase(fase) / corpus


def carpeta_corpus(fase, corpus):
    """Carpeta de resultados de una fase para un corpus.

    Ejemplo: carpeta_corpus(2, 'chbmit') -> ALMA/outputs/fase_02_preparacion/chbmit
    """
    _comprobar_fase(fase)
    _comprobar_corpus(corpus, fase)
    return RUTA_OUTPUTS / NOMBRES_FASE[fase] / corpus


def carpeta_comun(fase):
    """Carpeta de resultados de los notebooks comunes de una fase.

    Ejemplo: carpeta_comun(2) -> ALMA/outputs/fase_02_preparacion/comun
    """
    _comprobar_fase(fase)
    return RUTA_OUTPUTS / NOMBRES_FASE[fase] / CARPETA_COMUN


def carpeta_salida(fase, notebook, corpus=None):
    """Carpeta donde guarda un notebook. La crea si no existe.

    corpus: 'tusz' o 'chbmit'; 'comun' para los comunes que guardan ahí; None si guarda en la raíz de la fase (F07.01).
    Ejemplos: carpeta_salida(5, '39_tipo_dudoso', 'tusz') -> ALMA/outputs/fase_05_clasificacion/tusz/39_tipo_dudoso
              carpeta_salida(7, '01_sistema')             -> ALMA/outputs/fase_07_sistema/01_sistema
    """
    _comprobar_fase(fase)
    if corpus is None:
        base = RUTA_OUTPUTS / NOMBRES_FASE[fase]
    else:
        base = carpeta_comun(fase) if corpus == CARPETA_COMUN else carpeta_corpus(fase, corpus)
    (base / notebook).mkdir(parents=True, exist_ok=True)
    return base / notebook


def carpeta_modelos(corpus):
    """Resultados de la fase de modelos de un corpus: 🧒 CHB-MIT -> Fase 3 (predicción), 🏥 TUSZ -> Fase 4 (detección).

    Para el código común que sirve a los dos corpus. Ejemplo: carpeta_modelos('tusz') -> outputs/fase_04_deteccion/tusz
    """
    _comprobar_corpus(corpus)
    return carpeta_corpus(FASE_MODELOS[corpus], corpus)


def ruta_senales(corpus):
    """Señal preprocesada (F02.02): un .npy por tramo, en <split>/<clase>/ (TUSZ) o <paciente>/<clase>/ (CHB-MIT)."""
    return carpeta_corpus(2, corpus) / '02_preprocesado' / 'senales'


def ruta_clips(corpus):
    """Clips del adaptador (F02.05): un .npy por tramo (clips, pasos, 16, 40), con la misma ruta que su señal de F02.02."""
    return carpeta_corpus(2, corpus) / '05_adaptador' / 'clips'


def ruta_paquetes(corpus):
    """Paquetes de la primera versión de la red (antigua): las ventanas de cada conjunto y partición en un .npy."""
    return carpeta_modelos(corpus) / '01_datos_red' / 'paquetes'


def ruta_caracteristicas(corpus):
    """Características de la línea base: potencia relativa por banda y canal, para los modelos clásicos."""
    return carpeta_modelos(corpus) / '02_linea_base' / 'caracteristicas'


# 🏥 TUSZ: notebooks y resultados de cada fase (no tiene Fase 3)
RUTA_FASE_01_TUSZ = carpeta_notebooks(1, CORPUS_TUSZ)
RUTA_FASE_02_TUSZ = carpeta_notebooks(2, CORPUS_TUSZ)
RUTA_FASE_04_TUSZ = carpeta_notebooks(4, CORPUS_TUSZ)
RUTA_FASE_05_TUSZ = carpeta_notebooks(5, CORPUS_TUSZ)
RUTA_OUTPUTS_FASE_01_TUSZ = carpeta_corpus(1, CORPUS_TUSZ)
RUTA_OUTPUTS_FASE_02_TUSZ = carpeta_corpus(2, CORPUS_TUSZ)
RUTA_OUTPUTS_FASE_04_TUSZ = carpeta_corpus(4, CORPUS_TUSZ)
RUTA_OUTPUTS_FASE_05_TUSZ = carpeta_corpus(5, CORPUS_TUSZ)
RUTA_SENALES_TUSZ = ruta_senales(CORPUS_TUSZ)
RUTA_PAQUETES_TUSZ = ruta_paquetes(CORPUS_TUSZ)
RUTA_CARACTERISTICAS_TUSZ = ruta_caracteristicas(CORPUS_TUSZ)

# 🧒 CHB-MIT: notebooks y resultados de cada fase (solo hasta la Fase 3)
RUTA_FASE_01_CHBMIT = carpeta_notebooks(1, CORPUS_CHBMIT)
RUTA_FASE_02_CHBMIT = carpeta_notebooks(2, CORPUS_CHBMIT)
RUTA_FASE_03_CHBMIT = carpeta_notebooks(3, CORPUS_CHBMIT)
RUTA_OUTPUTS_FASE_01_CHBMIT = carpeta_corpus(1, CORPUS_CHBMIT)
RUTA_OUTPUTS_FASE_02_CHBMIT = carpeta_corpus(2, CORPUS_CHBMIT)
RUTA_OUTPUTS_FASE_03_CHBMIT = carpeta_corpus(3, CORPUS_CHBMIT)
RUTA_SENALES_CHBMIT = ruta_senales(CORPUS_CHBMIT)
RUTA_PAQUETES_CHBMIT = ruta_paquetes(CORPUS_CHBMIT)
RUTA_CARACTERISTICAS_CHBMIT = ruta_caracteristicas(CORPUS_CHBMIT)

# Fase 7 · sistema: cada ejecución guarda su carpeta aquí, sin separar por corpus (<fecha_hora>_<fichero>/)
RUTA_OUTPUTS_FASE_07 = RUTA_OUTPUTS / NOMBRES_FASE[7]

# Modelos directos de la localización de fuentes (uno por conjunto de electrodos, ~10 MB cada uno).
# Se calculan la primera vez y se reutilizan en todos los notebooks (tfm_comun/senal/fuentes.py)
RUTA_MODELOS_CABEZA = RUTA_OUTPUTS / 'comun' / 'modelos_cabeza'


def carpeta_resultados(nombre):
    """Prepara la carpeta de resultados de un notebook y su subcarpeta de figuras.

    Crea outputs/<nombre>/figuras si no existe (también las carpetas intermedias) y devuelve las dos rutas.
    Ejemplo: carpeta, figuras = carpeta_resultados('fase_01_exploracion/tusz/03_visualizacion')
    """
    carpeta = RUTA_OUTPUTS / nombre
    figuras = carpeta / 'figuras'
    figuras.mkdir(parents=True, exist_ok=True)
    return carpeta, figuras


# buscar_edf() e indice_edf() están en tfm_comun/dataset/tusz/ficheros.py (son de TUSZ, no rutas generales)
