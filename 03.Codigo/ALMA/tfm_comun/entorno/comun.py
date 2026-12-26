"""
Lo que todos los notebooks importan y configuran igual, en dos líneas.

Motivo para cambiar: que cambie lo que casi todos los notebooks necesitan al empezar.

Uso, en la primera celda de código:

    import sys; from pathlib import Path
    sys.path.insert(0, str(next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / 'tfm_comun').is_dir())))
    from tfm_comun.entorno.comun import *
    CONFIG = cargar_configuracion_comun(extra=['torch', 'mne'], detalle=False)

- El "import *" trae al notebook lo que hay en __all__ (abajo): np, pd, plt, las tablas, las rutas...
  Una función no puede hacerlo: lo que importa se queda dentro de ella.
- cargar_configuracion_comun() comprueba las librerías y prepara semillas, letra de las figuras y cronómetro.
- Lo PROPIO de cada notebook se importa en la celda siguiente, a la vista. Las librerías de "extra" también:
  aquí solo se comprueba que están instaladas.

Para que todos los notebooks lo tengan, se añade aquí. Si solo lo usan unos pocos, va en esos notebooks.
"""

import sys

# 1) Si la celda se ejecuta otra vez, se olvida el código de tfm_comun ya cargado: así se lee el que hay ahora en disco
for _modulo in [m for m in sys.modules if m.startswith('tfm_comun.') and m not in ('tfm_comun.entorno', __name__)]:
    del sys.modules[_modulo]

# 2) Las básicas tienen que estar antes de importarlas: si falta alguna, se instala
from tfm_comun.entorno.instalacion import instalada, instalar, version_instalada
from tfm_comun.entorno.librerias import BASICAS, requisitos_de

_faltan = [pip for nombre, (pip, _) in BASICAS.items() if not instalada(nombre)]
if _faltan:
    instalar(_faltan)

# 3) Python y librerías que usan todos
import json
import platform
import random
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Markdown, display
from tqdm.auto import tqdm

# 4) Lo de tfm_comun que usan todos
from tfm_comun.entorno.arranque import SEMILLA, Cronometro, entradas_disponibles
from tfm_comun.entorno.cierre import cerrar_notebook, comprobar
from tfm_comun.entorno.requisitos import comprobar_requisitos
from tfm_comun.entorno.rutas import carpeta_corpus, carpeta_salida
from tfm_comun.visual.colores import COLORES_ESQUEMA
from tfm_comun.visual.ficheros import mostrar_fichero
from tfm_comun.visual.guardar import guardar, guardar_figura
from tfm_comun.visual.numeros import decimal
from tfm_comun.visual.tablas import con_separadores, mostrar_destacado
from tfm_comun.visual.tipografia import ESTILO_TIMES

# Lo que llega al notebook con "import *"
__all__ = [
    'cargar_configuracion_comun',
    'json', 'time', 'Path',                                               # Python
    'np', 'pd', 'plt', 'tqdm', 'display', 'Markdown',                     # librerías
    'carpeta_corpus', 'carpeta_salida', 'entradas_disponibles',           # dónde están los datos, dónde se guarda y qué falta
    'con_separadores', 'mostrar_destacado', 'mostrar_fichero', 'decimal', # tablas, ficheros y números
    'guardar', 'guardar_figura', 'COLORES_ESQUEMA',                       # guardar y enseñar; colores de las figuras
    'comprobar', 'cerrar_notebook',                                       # el final del notebook
]


@dataclass
class Configuracion:
    """Lo que el notebook usa después: versiones, cronómetro y dónde se hacen las cuentas de las redes."""
    versiones: dict
    cronometro: Cronometro
    dispositivo: object = None      # torch.device (la tarjeta gráfica si la hay). None si no se pide torch


def cargar_configuracion_comun(extra=(), detalle=False, semilla=SEMILLA):
    """Prepara lo común de un notebook y lo resume en una línea.

    Parámetros:
        extra: librerías que necesita además de las básicas, p. ej. ['torch', 'mne'] (catálogo: librerias.py).
        detalle: True enseña la tabla de librerías y las versiones. False, solo "OK" y los avisos importantes:
            una librería que falta o se acaba de instalar, o PyTorch sin tarjeta gráfica.
        semilla: para random y numpy (las redes fijan la suya al entrenar).
    Devuelve: Configuracion, con .versiones, .cronometro y .dispositivo
    """
    cronometro = Cronometro()

    # 1) Librerías: instala lo que falte y para con un error si no puede
    requisitos = requisitos_de(extra)
    comprobar_requisitos(requisitos, detalle=detalle)
    versiones = {'Python': platform.python_version(), **{nombre: version_instalada(pip) for nombre, (pip, _, _) in requisitos.items()}}
    if detalle:
        print('\n'.join(f'{nombre:<11} {version}' for nombre, version in versiones.items()))

    # 2) Semillas y letra Times en todas las figuras
    random.seed(semilla)
    np.random.seed(semilla)
    plt.rcParams.update(ESTILO_TIMES)

    # 3) Con PyTorch, elegir la tarjeta gráfica y avisar si no hay (se importa aquí porque tarda y no todos lo usan)
    dispositivo, donde = None, ''
    if 'torch' in extra:
        from tfm_comun.entorno.dispositivo import elegir_dispositivo
        dispositivo, ficha = elegir_dispositivo()
        donde = f' · {ficha["dispositivo"]}: {ficha["nombre"]}'
        if ficha['aviso']:
            print(f'⚠️ {ficha["aviso"]}')

    # 4) Si la celda se vuelve a ejecutar, este fichero también se lee otra vez del disco
    sys.modules.pop(__name__, None)

    print(f'✅ Configuración e importación de librerías OK{donde}')
    return Configuracion(versiones, cronometro, dispositivo)
