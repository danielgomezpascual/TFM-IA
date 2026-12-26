"""
Cierre común de los notebooks: las comprobaciones y lo que se guarda y se dice al final.

Motivo para cambiar: que cambie cómo termina un notebook.
Cada notebook decide QUÉ comprueba y QUÉ concluye; aquí solo está cómo se enseña, igual en todos.

    comprobaciones = comprobar([
        ('1. Ningún paciente en dos pliegues', repetidos, '195 pacientes'),
    ])
    cerrar_notebook('F05.40.TUSZ · El título', RUTA_NOTEBOOK, CONFIG,
                    tablas={'Resultados': TABLA}, comprobaciones=comprobaciones,
                    conclusiones=['**1. Lo primero.** ...', '**2. Lo segundo.** ...'], corpus='tusz')
"""

import time

import pandas as pd
from IPython.display import Markdown, display

from tfm_comun.visual.guardar import guardar
from tfm_comun.visual.tablas import con_separadores


def comprobar(lista):
    """Tabla de comprobaciones, con ✅ si no hay fallos y ❌ si los hay.

    Parámetros:
        lista: una fila por comprobación: (qué se comprueba, cuántos fallos, detalle).
    Devuelve: la tabla (columnas fallos, detalle y estado), para cerrar_notebook().
    """
    tabla = pd.DataFrame(lista, columns=['comprobación', 'fallos', 'detalle']).set_index('comprobación')
    tabla['fallos'] = tabla.fallos.astype(int)
    tabla['estado'] = tabla.fallos.map(lambda fallos: '✅' if fallos == 0 else '❌')
    display(con_separadores(tabla, decimales=0))
    mal = int((tabla.fallos > 0).sum())
    print(f'✅ Las {len(tabla)} comprobaciones están bien' if mal == 0 else f'❌ {mal} de {len(tabla)} comprobaciones han fallado')
    return tabla


def cerrar_notebook(titulo, carpeta, config, tablas, comprobaciones, conclusiones, corpus=None):
    """Guarda el resumen del notebook en texto y enseña las conclusiones y cuánto ha tardado.

    Parámetros:
        titulo: código y nombre, p. ej. 'F07.01 · El sistema'.
        carpeta: dónde se guarda el resumen: summary.txt, o summary_<corpus>.txt si se da el corpus.
        config: lo que devolvió cargar_configuracion_comun() (versiones y cronómetro).
        tablas: {título: tabla}. Se escriben tal cual: si sobran decimales, se redondean antes.
        comprobaciones: lo que devolvió comprobar(). Se añade sola al resumen. Si algo ha fallado, sale un aviso.
        conclusiones: lista de frases (Markdown), una por párrafo.
    """
    # 1) Las conclusiones, con un aviso si alguna comprobación ha fallado
    parrafos = list(conclusiones)
    falladas = comprobaciones.index[comprobaciones.fallos > 0]
    if len(falladas):
        parrafos.append(f'❌ **No te fíes de estas conclusiones hasta revisar lo que ha fallado:** {"; ".join(falladas)}.')

    # 2) El resumen, en texto: conclusiones, tablas y comprobaciones
    versiones = ' · '.join(f'{nombre} {version}' for nombre, version in config.versiones.items())
    partes = [f'=== {titulo} ===\n{time.strftime("%Y-%m-%d %H:%M")} · {config.cronometro.texto()}\n{versiones}',
              '--- Conclusiones ---\n' + '\n'.join(parrafos).replace('**', '')]
    partes += [f'--- {nombre} ---\n{tabla.to_string()}' for nombre, tabla in {**tablas, 'Comprobaciones': comprobaciones}.items()]
    nombre_fichero = f'summary_{corpus}.txt' if corpus else 'summary.txt'
    guardar('\n\n'.join(partes) + '\n', carpeta / nombre_fichero, 'las conclusiones y las tablas del notebook, en texto')

    # 3) Y en el notebook
    display(Markdown('\n\n'.join(parrafos)))
    print(config.cronometro.texto())
