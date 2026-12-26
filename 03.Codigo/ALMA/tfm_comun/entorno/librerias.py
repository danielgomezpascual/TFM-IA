"""
Catálogo de librerías externas del TFM: cómo se llama cada una en pip y para qué se usa.

Motivo para cambiar: que el TFM use una librería nueva.

Antes cada notebook tenía su propia lista en requisitos.py. Ahora hay un solo catálogo y cada notebook dice solo
los nombres de las que necesita ADEMÁS de las básicas:

    CONFIG = cargar_configuracion_comun(extra=['torch', 'mne'])

¿Falta una? Se añade una línea a EXTRAS. Las listas de requisitos.py siguen ahí para los notebooks anteriores.
"""

# nombre para importar -> (nombre para pip, para qué se usa)
BASICAS = {
    'numpy': ('numpy', 'cálculo con matrices'),
    'pandas': ('pandas', 'tablas'),
    'matplotlib': ('matplotlib', 'figuras'),
    'tqdm': ('tqdm', 'barras de progreso'),
}

EXTRAS = {
    'torch': ('torch', 'redes neuronales (PyTorch), en la GPU si la hay'),
    'sklearn': ('scikit-learn', 'métricas (AUC, F1) y modelos sencillos'),
    'xgboost': ('xgboost', 'XGBoost: árboles de decisión encadenados'),
    'mne': ('mne', 'leer los EDF'),
    'scipy': ('scipy', 'remuestrear, filtrar, espectros y pruebas estadísticas'),
    'joblib': ('joblib', 'guardar modelos entrenados'),
    'papermill': ('papermill', 'ejecutar un notebook desde otro, con parámetros'),
    'ipywidgets': ('ipywidgets', 'controles dentro del notebook (desplegables, botones)'),
    'nibabel': ('nibabel', 'leer el cerebro plantilla y su atlas'),
    'pyvista': ('pyvista', 'dibujar el cerebro en 3D'),
}


def requisitos_de(extra=()):
    """Las básicas y las que se piden, en el formato que espera comprobar_requisitos().

    Ejemplo: requisitos_de(['mne']) -> numpy, pandas, matplotlib, tqdm y mne, todas obligatorias.
    """
    desconocidas = [nombre for nombre in extra if nombre not in {**BASICAS, **EXTRAS}]
    if desconocidas:
        raise ValueError(f'No conozco {", ".join(desconocidas)}. Añade una línea a EXTRAS en tfm_comun/entorno/librerias.py '
                         f'(nombre para importar, nombre para pip y para qué se usa).')
    elegidas = {**BASICAS, **{nombre: EXTRAS[nombre] for nombre in extra if nombre in EXTRAS}}
    return {nombre: (pip, para_que, True) for nombre, (pip, para_que) in elegidas.items()}
