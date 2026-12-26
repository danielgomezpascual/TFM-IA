"""
Guardar y enseñar: escribir un fichero o una figura y mostrarlo, en una sola llamada.

Motivo para cambiar: que cambie cómo se escribe en disco lo que genera un notebook.
Cómo se enseña lo guardado: visual/ficheros.py (mostrar_fichero).

    guardar(TABLA, RUTA_NOTEBOOK / 'notas_tusz.csv', 'una fila por crisis, con su nota')
    guardar(CIFRAS, RUTA_NOTEBOOK / 'decision_tusz.json', 'si se acepta y con qué cifras')
    guardar_figura(fig, RUTA_NOTEBOOK, 'aciertos_tusz')
"""

import json

import matplotlib.pyplot as plt
import numpy as np

from tfm_comun.visual.ficheros import mostrar_fichero


def _para_json(valor):
    """Lo que JSON no sabe escribir: los números de numpy, como números; lo demás (rutas, fechas), como texto."""
    return valor.item() if isinstance(valor, np.generic) else str(valor)


def _guardar_csv(tabla, ruta):
    # El índice solo se guarda si tiene nombre ('paciente'...): el que es solo 0, 1, 2... no dice nada
    tabla.to_csv(ruta, index=any(nombre is not None for nombre in tabla.index.names))


def _guardar_json(contenido, ruta):
    ruta.write_text(json.dumps(contenido, indent=4, ensure_ascii=False, default=_para_json), encoding='utf-8')


def _guardar_txt(texto, ruta):
    ruta.write_text(texto, encoding='utf-8')


def _guardar_npy(matriz, ruta):
    np.save(ruta, matriz)


# Para otro tipo de fichero: una función y una línea aquí (y su lector en visual/ficheros.py)
_ESCRITORES = {'.csv': _guardar_csv, '.json': _guardar_json, '.txt': _guardar_txt, '.npy': _guardar_npy}


def guardar(contenido, ruta, que_es):
    """Guarda un fichero y lo enseña, leído otra vez del disco. La extensión dice cómo se guarda.

    Parámetros:
        contenido: una tabla (.csv), un diccionario (.json), un texto (.txt) o una matriz (.npy).
        ruta: dónde se guarda.
        que_es: una frase que explica qué guarda.
    """
    escribir = _ESCRITORES.get(ruta.suffix)
    assert escribir, f'guardar() no sabe escribir {ruta.suffix}. Sabe: {", ".join(_ESCRITORES)}.'
    escribir(contenido, ruta)
    mostrar_fichero(ruta, que_es)


def guardar_figura(fig, carpeta, nombre, rematar=True):
    """Guarda una figura en <carpeta>/figuras/<nombre>.png y la muestra.

    rematar: quita las líneas de arriba y de la derecha y ajusta los márgenes. False si la figura ya viene terminada
        (las que dibuja una función de tfm_comun) o lleva mapas de colores o cabezas.
    """
    if rematar:
        for eje in fig.axes:
            for lado in ('top', 'right'):
                if lado in eje.spines:
                    eje.spines[lado].set_visible(False)
        fig.tight_layout()
    (carpeta / 'figuras').mkdir(parents=True, exist_ok=True)
    fig.savefig(carpeta / 'figuras' / f'{nombre}.png', dpi=150, bbox_inches='tight')
    plt.show()
