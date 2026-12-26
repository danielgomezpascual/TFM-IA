"""Requisitos de cada notebook: qué librerías necesita, si están instaladas y, si no, instalarlas.

Motivo para cambiar: que un notebook necesite librerías nuevas o cambie cómo se enseña la comprobación.
Cómo se detecta la GPU: entorno/gpu_nvidia.py. Cómo se instala con pip: entorno/instalacion.py.
Se llama al principio del notebook, ANTES de importar nada más. Si falta alguna librería, la instala
sola con pip en el mismo Python del notebook (el del .venv) y sigue, normalmente sin reiniciar el kernel.

Dos tipos de librería:
    - obligatorias: sin ellas el notebook no funciona -> si no se pueden instalar, se para con un error.
    - opcionales: solo hacen falta para una parte (p. ej. el 3D) -> si no se pueden instalar, aviso en 🔴
      y el notebook sigue (esa parte se salta).

Uso:
    disponibles = comprobar_requisitos(REQUISITOS_03V)
    if disponibles['pyvista']: ...
"""

import pandas as pd
from IPython.display import Markdown, display

from tfm_comun.entorno.instalacion import instalada, instalar, reinstalar_torch_gpu, version_instalada


# Cada librería: nombre para importar -> (nombre para pip, para qué se usa, obligatoria)
REQUISITOS_03V = {
    'numpy': ('numpy', 'cálculo con matrices', True),
    'pandas': ('pandas', 'tablas', True),
    'matplotlib': ('matplotlib', 'figuras', True),
    'scipy': ('scipy', 'espectros (Welch) y espectrogramas', True),
    'mne': ('mne', 'leer el EDF, montaje, filtros y localización de fuentes', True),
    'nibabel': ('nibabel', 'leer el cerebro plantilla y su atlas (sección 14)', True),
    'pyvista': ('pyvista', 'dibujar el cerebro en 3D (sección 14)', False),
    'pyvistaqt': ('pyvistaqt', 'motor 3D de MNE (sección 14)', False),
    'PyQt6': ('pyqt6', 'ventanas del 3D (sección 14)', False),
    'trame_pyvista': ('trame-pyvista[jupyter]', 'girar el cerebro 3D dentro del notebook (sección 14)', False),
    'ipywidgets': ('ipywidgets', 'controles de Jupyter (3D interactivo y barras de progreso)', False),
}


REQUISITOS_05_ATAJOS = {
    'numpy': ('numpy', 'cálculo con matrices', True),
    'pandas': ('pandas', 'tablas', True),
    'matplotlib': ('matplotlib', 'figuras', True),
    'sklearn': ('scikit-learn', 'AUROC y modelos sencillos (regresión logística y árboles) con solo metadatos', True),
}


# F02.04.TUSZ (auditoría de atajos de 🏥 TUSZ): solo tablas, AUROC y modelos sencillos con metadatos
REQUISITOS_FASE_02_AUDITORIA_TUSZ = {
    'numpy': ('numpy', 'cálculo con matrices', True),
    'pandas': ('pandas', 'tablas', True),
    'matplotlib': ('matplotlib', 'figuras', True),
    'sklearn': ('scikit-learn', 'AUROC y modelos sencillos (regresión logística y árboles) con solo metadatos', True),
}


REQUISITOS_FASE_03_DATOS = {
    'numpy': ('numpy', 'cálculo con matrices', True),
    'pandas': ('pandas', 'tablas', True),
    'matplotlib': ('matplotlib', 'figuras', True),
    'tqdm': ('tqdm', 'barra de progreso al crear los paquetes', True),
    'torch': ('torch', 'red neuronal: Dataset, DataLoader y tensores (PyTorch)', True),
}


REQUISITOS_FASE_03_LINEA_BASE = {
    'numpy': ('numpy', 'cálculo con matrices', True),
    'pandas': ('pandas', 'tablas', True),
    'matplotlib': ('matplotlib', 'figuras', True),
    'scipy': ('scipy', 'espectro de cada ventana (Welch)', True),
    'sklearn': ('scikit-learn', 'regresión logística, AUROC y curvas ROC', True),
    'xgboost': ('xgboost', 'XGBoost: árboles de decisión encadenados', True),
    'joblib': ('joblib', 'guardar los modelos entrenados', True),
    'tqdm': ('tqdm', 'barra de progreso al calcular las características', True),
}


# F03.03 (contexto y normalización por paciente) usa las mismas librerías que la línea base
REQUISITOS_FASE_03_CONTEXTO = REQUISITOS_FASE_03_LINEA_BASE


# F03.04 (la red neuronal): las de la línea base (espectro, AUC, tablas) + PyTorch
REQUISITOS_FASE_03_RED = {
    **REQUISITOS_FASE_03_LINEA_BASE,
    'torch': ('torch', 'la red neuronal: capas, entrenamiento en la GPU (PyTorch)', True),
}


# herramientas/visor_eeg.ipynb: ver el EEG de un paciente con las crisis marcadas
REQUISITOS_VISOR = {
    'numpy': ('numpy', 'cálculo con matrices', True),
    'pandas': ('pandas', 'tablas (inventario de F01.01 y anotaciones)', True),
    'matplotlib': ('matplotlib', 'dibujar el EEG', True),
    'scipy': ('scipy', 'filtro paso banda y notch', True),
    'mne': ('mne', 'leer el EDF y montaje TCP', True),
    'ipywidgets': ('ipywidgets', 'los controles del visor (desplegables, deslizador, botones)', True),
    'pyvista': ('pyvista', 'el cerebro 3D del botón 🧠 (sin él, solo la cabeza)', False),
}


# ---- Fase 1 y Fase 2 (añadidos al aplicar a sus notebooks las normas de F02.07-F03.02) ----
_BASICAS = {
    'pandas': ('pandas', 'tablas', True),
    'matplotlib': ('matplotlib', 'figuras', True),
}

# F01.01 (inventario): solo tablas; la cabecera EDF se lee a mano, sin MNE
REQUISITOS_FASE_01_INVENTARIO = dict(_BASICAS)

# F01.02 (EDA)
REQUISITOS_FASE_01_EDA = {'numpy': ('numpy', 'cálculo con matrices', True), **_BASICAS}

# F01.03 (lanzador del F01.03v)
REQUISITOS_FASE_01_LANZADOR = {
    **_BASICAS,
    'papermill': ('papermill', 'ejecutar el F01.03v una vez por tipo de crisis, con parámetros', True),
}

# F02.01 (selección de tramos) y F02.04 (particiones y balanceo): solo tablas, no se lee señal
REQUISITOS_FASE_02_TABLAS = {'numpy': ('numpy', 'cálculo con matrices', True), **_BASICAS}

# F02.02 (preprocesado): lee los EDF
REQUISITOS_FASE_02_PREPROCESADO = {
    'numpy': ('numpy', 'cálculo con matrices', True),
    **_BASICAS,
    'scipy': ('scipy', 'remuestreo, filtros y espectro (Welch)', True),
    'mne': ('mne', 'leer los EDF', True),
    'tqdm': ('tqdm', 'barra de progreso del bucle de ficheros', True),
}

# F02.04.CHB (auditoría de atajos): lee los .npy de F02.02.CHB para medir los pitidos
REQUISITOS_FASE_02_AUDITORIA = {
    'numpy': ('numpy', 'cálculo con matrices', True),
    **_BASICAS,
    'scipy': ('scipy', 'espectro (Welch) de cada trozo, para medir los pitidos', True),
    'tqdm': ('tqdm', 'barra de progreso al leer la señal', True),
}

# F02.03 (ventanas): lee los .npy de F02.02
REQUISITOS_FASE_02_VENTANAS = {
    'numpy': ('numpy', 'cálculo con matrices', True),
    **_BASICAS,
    'tqdm': ('tqdm', 'barra de progreso al cortar los tramos', True),
}


# F02.05 (adaptador común): lee los .npy de F02.02 y los convierte en clips para la red
REQUISITOS_FASE_02_ADAPTADOR = {
    'numpy': ('numpy', 'cálculo con matrices y la FFT de cada segundo', True),
    **_BASICAS,
    'scipy': ('scipy', 'filtro de muesca para quitar las agujas (pitidos)', True),
    'sklearn': ('scikit-learn', 'AUROC: si el relleno o una aguja delatan la clase', True),
    'mne': ('mne', 'nombres de los 22 canales TCP de F02.02.TUSZ (de dónde se sacan los 16 comunes)', True),
    'tqdm': ('tqdm', 'barra de progreso al adaptar los tramos', True),
}


# F02.05 · lanzador: ejecuta el adaptador una vez por corpus con papermill y compara los resultados
REQUISITOS_FASE_02_LANZADOR = {
    **_BASICAS,
    'papermill': ('papermill', 'ejecutar el F02.05 una vez por corpus, con parámetros', True),
}


# F02.06 (listo para la red, de cada corpus): solo tablas, pesos y AUROC; no lee la señal
REQUISITOS_FASE_02_LISTO_RED = {
    'numpy': ('numpy', 'cálculo con matrices', True),
    **_BASICAS,
    'sklearn': ('scikit-learn', 'AUROC con pesos: si el paciente o el relleno delatan la clase', True),
}


# F02.07 (cargar los clips, común): tablas, tensores y comprobaciones; la GPU si la hay
REQUISITOS_FASE_02_CLIPS = {
    'numpy': ('numpy', 'cálculo con matrices', True),
    **_BASICAS,
    'tqdm': ('tqdm', 'barra de progreso al leer los clips', True),
    'torch': ('torch', 'tensores y lotes para la red (PyTorch), en la GPU si la hay', True),
}


# F03.02.CHB (línea base por niño en 🧒 CHB-MIT): medidas de los clips, XGBoost por ronda y figuras. Sin PyTorch
REQUISITOS_FASE_03_LINEA_BASE_CHBMIT = {
    'numpy': ('numpy', 'cálculo con matrices', True),
    **_BASICAS,
    'xgboost': ('xgboost', 'XGBoost: árboles de decisión encadenados (un modelo por ronda)', True),
    'tqdm': ('tqdm', 'barra de progreso al medir los clips y entrenar las rondas', True),
}

# F04.02.TUSZ (línea base de la detección en 🏥 TUSZ): medidas de los clips, un XGBoost general y figuras. Sin PyTorch
REQUISITOS_FASE_04_LINEA_BASE_TUSZ = {
    'numpy': ('numpy', 'cálculo con matrices', True),
    **_BASICAS,
    'xgboost': ('xgboost', 'XGBoost: árboles de decisión encadenados (un modelo general para todos los pacientes)', True),
    'tqdm': ('tqdm', 'barra de progreso al medir los clips y entrenar los modelos', True),
}

# F04.03.TUSZ (red general de detección en 🏥 TUSZ): PyTorch para la red; scikit-learn para la AUC de validación;
# xgboost porque se reutiliza deteccion/ (lo importa la línea base de F04.02.TUSZ)
REQUISITOS_FASE_04_RED_TUSZ = {
    'numpy': ('numpy', 'cálculo con matrices', True),
    **_BASICAS,
    'torch': ('torch', 'la red neuronal (PyTorch), en la GPU si la hay', True),
    'sklearn': ('scikit-learn', 'AUC de validación para saber cuándo parar', True),
    'xgboost': ('xgboost', 'lo importa deteccion/ (las notas de la línea base de F04.02.TUSZ)', True),
    'tqdm': ('tqdm', 'barra de progreso al entrenar y al poner nota', True),
}

# F03.04.CHB (red general por niño en 🧒 CHB-MIT): PyTorch para la red; scikit-learn para la AUC de validación;
# xgboost porque se reutilizan las columnas de notas de la línea base (linea_base/)
# F04.06.TUSZ (examen en continuo): lo de la red general + leer los EDF enteros y preprocesarlos como F02.02
REQUISITOS_FASE_04_CONTINUO_TUSZ = {
    **REQUISITOS_FASE_04_RED_TUSZ,
    'mne': ('mne', 'leer los EDF enteros de 🏥 TUSZ', True),
    'scipy': ('scipy', 'remuestrear y filtrar la señal (como F02.02)', True),
}

# F04.07.TUSZ (alarmas): solo tablas, cuentas y figuras (no entrena ni lee clips)
REQUISITOS_FASE_04_ALARMAS_TUSZ = {
    'numpy': ('numpy', 'cálculo con matrices', True),
    **_BASICAS,
    'xgboost': ('xgboost', 'lo importa deteccion/', True),
}


REQUISITOS_FASE_03_RED_CHBMIT = {
    'numpy': ('numpy', 'cálculo con matrices', True),
    **_BASICAS,
    'torch': ('torch', 'la red neuronal (PyTorch), en la GPU si la hay', True),
    'sklearn': ('scikit-learn', 'AUC de validación para saber cuándo parar', True),
    'xgboost': ('xgboost', 'lo importa linea_base/ (columnas de las notas de F03.02.CHB)', True),
    'tqdm': ('tqdm', 'barra de progreso al entrenar las redes', True),
}


# F02.08 (preentreno sin etiquetas de la DCRNN, común): PyTorch y tablas
REQUISITOS_FASE_02_PREENTRENO = {
    'numpy': ('numpy', 'cálculo con matrices', True),
    **_BASICAS,
    'torch': ('torch', 'la red de grafos y su preentreno (PyTorch), en la GPU si la hay', True),
    'tqdm': ('tqdm', 'barra de progreso al leer los clips y entrenar', True),
}


def comprobar_requisitos(requisitos, instalar_faltan=True, detalle=True):
    """Comprueba que están instaladas las librerías del notebook, instala las que falten y lo enseña en una tabla.

    Parámetros:
        requisitos: diccionario como REQUISITOS_03V.
        instalar_faltan: si es True (por defecto), instala con pip lo que falte.
        detalle: si es False y ya estaba todo instalado, no enseña nada (lo usa entorno/comun.py).
    Qué hace:
        1. Mira si cada librería se puede importar.
        2. Si falta alguna y instalar_faltan=True, la instala con pip (en el Python del notebook) y vuelve a mirar.
        3. Enseña una tabla: ✅ ya estaba (con versión), 🆕 recién instalada, ❌ falta (obligatoria),
           🔴 falta (opcional).
        4. Si sigue faltando alguna obligatoria, para con un error. Si solo faltan opcionales, avisa y sigue.
    Devuelve: {nombre para importar: True/False}, para saber luego qué partes se pueden ejecutar.
    """
    antes = {modulo: instalada(modulo) for modulo in requisitos}
    if instalar_faltan and not all(antes.values()):
        instalar([requisitos[m][0] for m, ok in antes.items() if not ok])
    reinstalado = instalar_faltan and 'torch' in requisitos and antes.get('torch') and reinstalar_torch_gpu()

    filas, disponibles = [], {}
    for modulo, (nombre_pip, para_que, obligatoria) in requisitos.items():
        disponibles[modulo] = instalada(modulo)
        if disponibles[modulo]:
            estado = '✅' if antes[modulo] else '🆕 recién instalada'
        else:
            estado = '❌ falta' if obligatoria else '🔴 falta (opcional)'
        filas.append({'librería': nombre_pip, 'estado': estado, 'versión': version_instalada(nombre_pip) or '-',
                      'para qué': para_que})
    if detalle or not all(antes.values()):
        display(pd.DataFrame(filas).set_index('librería').style.set_properties(**{'text-align': 'left'}))

    faltan = {m: requisitos[m] for m, ok in disponibles.items() if not ok}
    obligatorias = [pip for pip, _, obligatoria in faltan.values() if obligatoria]
    opcionales = [pip for pip, _, obligatoria in faltan.values() if not obligatoria]
    if opcionales:
        display(Markdown(f'🔴 **No se han podido instalar** {", ".join(opcionales)}: esas partes se saltarán. '
                         f'Revisa el mensaje de pip de arriba.'))
    if obligatorias:
        raise ModuleNotFoundError(f'No se han podido instalar: {", ".join(obligatorias)}. Revisa el mensaje de pip '
                                  f'de arriba o prueba en una celda: %pip install {" ".join(obligatorias)}')
    if reinstalado:
        display(Markdown('🔁 **PyTorch se ha cambiado por la versión con GPU.** Reinicia el kernel y vuelve a ejecutar el '
                         'notebook desde el principio (el PyTorch antiguo sigue cargado en este kernel).'))
    if not faltan and (detalle or not all(antes.values())):
        print('Todo lo necesario está instalado.' + ('' if all(antes.values()) else
              ' Si una recién instalada diera error al importarla, reinicia el kernel.'))
    return disponibles


# F04.14.TUSZ (datos de la rama de las ausencias): leer los EDF enteros de los pacientes con ausencias y limpiarlos como
# F02.02, cortar clips cortos y la auditoría corta de atajos (AUROC). Sin PyTorch ni XGBoost
REQUISITOS_FASE_04_AUSENCIAS_DATOS_TUSZ = {
    'numpy': ('numpy', 'cálculo con matrices y la FFT de cada segundo', True),
    **_BASICAS,
    'mne': ('mne', 'leer los EDF enteros de los pacientes con ausencias', True),
    'scipy': ('scipy', 'remuestrear y filtrar la señal (como F02.02)', True),
    'sklearn': ('scikit-learn', 'AUROC de la auditoría de atajos', True),
    'tqdm': ('tqdm', 'barra de progreso al leer los EDF y cortar los clips', True),
}

# F04.15.TUSZ (línea base de la rama de las ausencias): medidas de los clips, un XGBoost por pliegue y figuras. Sin PyTorch
REQUISITOS_FASE_04_AUSENCIAS_LINEA_BASE_TUSZ = {
    'numpy': ('numpy', 'cálculo con matrices', True),
    **_BASICAS,
    'xgboost': ('xgboost', 'XGBoost: un modelo por pliegue (dejando fuera un paciente con ausencias)', True),
    'sklearn': ('scikit-learn', 'lo necesita XGBoost para funcionar como modelo de scikit-learn', True),
    'tqdm': ('tqdm', 'barra de progreso al medir los clips y entrenar los pliegues', True),
}

# F04.16.TUSZ (examen en continuo de las ausencias): los XGBoost de la rama por pliegues y el detector general oficial
# por pliegues (la DCRNN con casi crisis se entrena con PyTorch, en la GPU si la hay)
REQUISITOS_FASE_04_AUSENCIAS_CONTINUO_TUSZ = {
    **REQUISITOS_FASE_04_RED_TUSZ,
    'xgboost': ('xgboost', 'los XGBoost de las dos ramas (ausencias y general), uno por pliegue', True),
}

# F04.17.TUSZ (red de la rama de las ausencias): la DCRNN de F04.05.TUSZ sobre los clips de 4 s (PyTorch, GPU si la hay)
REQUISITOS_FASE_04_AUSENCIAS_RED_TUSZ = dict(REQUISITOS_FASE_04_AUSENCIAS_CONTINUO_TUSZ)


# ---- 🧒 CHB-MIT ----
# F01.01.CHB (inventario): tablas, figura de la línea de tiempo y cabeceras de los EDF con MNE
REQUISITOS_FASE_01_INVENTARIO_CHBMIT = {
    'numpy': ('numpy', 'cálculo con matrices', True),
    **_BASICAS,
    'mne': ('mne', 'leer la cabecera de los EDF (fecha, duración y canales)', True),
}

# F01.02.CHB (EDA): tablas y figuras
REQUISITOS_FASE_01_EDA_CHBMIT = {'numpy': ('numpy', 'cálculo con matrices', True), **_BASICAS}

# F01.03v.CHB (ver una crisis): leer los EDF con MNE, filtros y espectros
REQUISITOS_FASE_01_VISUALIZACION_CHBMIT = {
    'numpy': ('numpy', 'cálculo con matrices', True),
    **_BASICAS,
    'scipy': ('scipy', 'espectros (Welch) y espectrogramas', True),
    'mne': ('mne', 'leer los EDF y filtrar la señal', True),
}


# F05.04.TUSZ (frecuencias altas en la clasificación): volver a leer del EDF el clip de cada crisis con un filtro
# ancho, medir 40-100 Hz y repetir el XGBoost de F05.02. Sin PyTorch (la red no se entrena: se reutilizan sus notas)
REQUISITOS_FASE_05_FRECUENCIAS_ALTAS = {
    'numpy': ('numpy', 'cálculo con matrices', True),
    **_BASICAS,
    'mne': ('mne', 'leer el EDF de cada crisis', True),
    'scipy': ('scipy', 'remuestrear y filtrar la señal con el filtro ancho', True),
    'sklearn': ('scikit-learn', 'F1, AUC y matriz de confusión', True),
    'xgboost': ('xgboost', 'XGBoost: el mismo modelo de F05.02.TUSZ, con y sin las medidas nuevas', True),
    'tqdm': ('tqdm', 'barra de progreso al leer los clips y entrenar los pliegues', True),
}


# F05.07.TUSZ (clasificar desde el detector) y F05.08.TUSZ (examen final de la clasificación en 🟢 eval): la red y
# XGBoost de la clasificación, y las alarmas del detector de la Fase 3 (sin leer EDF: los clips en continuo ya están)
REQUISITOS_FASE_05_DESDE_DETECTOR_TUSZ = {
    'numpy': ('numpy', 'cálculo con matrices', True),
    **_BASICAS,
    'torch': ('torch', 'la red de clasificación (PyTorch), en la GPU si la hay', True),
    'sklearn': ('scikit-learn', 'F1, AUC y matriz de confusión', True),
    'xgboost': ('xgboost', 'XGBoost: el de F05.05.TUSZ, vuelto a entrenar igual en cada pliegue', True),
    'tqdm': ('tqdm', 'barra de progreso al entrenar los pliegues y al leer clips', True),
}
REQUISITOS_FASE_05_EXAMEN_FINAL_TUSZ = REQUISITOS_FASE_05_DESDE_DETECTOR_TUSZ

# F05.08.TUSZ (clips realistas): lo de F05.07 y además leer los EDF de cada crisis y preprocesarlos como F02.02
REQUISITOS_FASE_05_CLIPS_REALISTAS_TUSZ = {
    **REQUISITOS_FASE_05_DESDE_DETECTOR_TUSZ,
    'mne': ('mne', 'leer el EDF de cada crisis', True),
    'scipy': ('scipy', 'remuestrear y filtrar la señal (como F02.02)', True),
}


# F00.01.TUSZ (comprobaciones antes de rehacer la detección): tablas, espectros de la señal de F02.02 (Welch) y un
# modelo sencillo que intenta adivinar el montaje con solo 💤 (regresión logística, pliegues por paciente)
REQUISITOS_FASE_00_COMPROBACIONES_TUSZ = {
    'numpy': ('numpy', 'cálculo con matrices', True),
    **_BASICAS,
    'scipy': ('scipy', 'espectro de cada ausencia y de su fondo (Welch)', True),
    'sklearn': ('scikit-learn', 'regresión logística, pliegues por paciente y AUROC', True),
    'tqdm': ('tqdm', 'barra de progreso al leer señales y clips', True),
}


# F02.05.TUSZ (lo normal de cada paciente): volver a leer y limpiar cada EDF entero (como F02.02.TUSZ), log-FFT por
# segundo, mediana de los 10 min anteriores y una primera mirada con AUROC
REQUISITOS_FASE_02_FONDO_PACIENTE_TUSZ = {
    **REQUISITOS_FASE_02_PREPROCESADO,
    'sklearn': ('scikit-learn', 'AUROC de la primera mirada (§9)', True),
}


# F03.00.CHB, F04.00.TUSZ y F05.00.TUSZ (pruebas de la entrada, el notebook 00 de cada fase): volver a leer los EDF con más canales y más
# frecuencias, medir cada clip con cuatro recetas y repetir el XGBoost de cada fase. Sin PyTorch
REQUISITOS_PRUEBAS_ENTRADA = {
    'numpy': ('numpy', 'cálculo con matrices', True),
    **_BASICAS,
    'mne': ('mne', 'leer los EDF', True),
    'scipy': ('scipy', 'remuestrear, filtrar y la prueba de Wilcoxon', True),
    'sklearn': ('scikit-learn', 'F1 y AUC de la clasificación', True),
    'xgboost': ('xgboost', 'XGBoost: el mismo modelo de cada fase, con cada receta', True),
    'tqdm': ('tqdm', 'barra de progreso al leer los EDF y entrenar', True),
}
