"""¿Son de fiar las etiquetas focal / generalizada de 🏥 TUSZ? Pistas para encontrar las dudosas (F05.13.TUSZ).

Motivo para cambiar: que cambie qué se considera una etiqueta dudosa.

Tres pistas:
    canales        el .csv de TUSZ dice en qué canales se marcó cada crisis. Una generalizada marcada al empezar en pocos
                   canales, o una focal marcada en casi todos, se contradice con su etiqueta.
    pegada         una generalizada que empieza justo al acabar una focal: puede ser la misma crisis, que se extiende.
    neurólogo      Tang et al. (2022) pidieron a un neurólogo que revisara 32 generalizadas que fallaba su modelo. Su lista
                   de 27 focales etiquetadas como generalizadas es pública (revision_neurologo_tang.csv, de
                   https://github.com/tsy935/eeg-gnn-ssl, data_tusz/focal_labeled_as_generalized.csv).
Las dos primeras no miran lo que dice ningún modelo. La tercera sí nació de los fallos de un modelo (el de Tang), así que
no se usa para quitar crisis de la nota.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from tfm_comun.dataset.tusz.anotaciones import leer_anotaciones

# Los límites, fijados el 2026-12-18 ANTES de leer las anotaciones de todas las crisis (solo se habían visto 16 ficheros)
VENTANA_INICIO_S = 3          # canales marcados en los 3 primeros segundos de la crisis
GN_POCOS_CANALES_PCT = 50     # generalizada dudosa: marcada al inicio en la mitad de los canales o menos
CF_CASI_TODOS_PCT = 90        # focal dudosa: marcada al inicio en el 90 % de los canales o más
PEGADA_S = 5                  # generalizada dudosa: empieza como mucho 5 s después de una focal
MIN_PARTE_DUDOSA_PCT = 5      # con menos dudosas que esto, no merece la pena entrenar de otra forma
MARGEN_S = 0.2                # dos marcas que solo se tocan no se solapan

POCOS, TODOS, PEGADA = 'GN en pocos canales', 'CF en casi todos los canales', 'GN pegada a una CF'
RUTA_REVISION_TANG = Path(__file__).with_name('revision_neurologo_tang.csv')


def con_inicio_real(crisis, inventario):
    """Añade inicio_real_s y fin_real_s (F01.01.TUSZ) a cada crisis. El _cNN del nombre es su orden en el fichero."""
    inv = inventario.sort_values(['file', 'start']).reset_index(drop=True)
    inv['crisis_id'] = inv.file + '_c' + inv.groupby('file').cumcount().map('{:02d}'.format)
    previa = inv.groupby('file')
    inv['tipo_previo'], inv['hueco_previo_s'] = previa.label.shift(), inv.start - previa.stop.shift()
    unida = crisis.merge(inv[['crisis_id', 'label', 'start', 'stop', 'tipo_previo', 'hueco_previo_s']],
                         on='crisis_id', how='left', validate='one_to_one')
    assert unida.tipo.equals(unida.label.rename('tipo')), 'Las crisis de F05.01 y de F01.01 no casan.'
    return unida.drop(columns='label').rename(columns={'start': 'inicio_real_s', 'stop': 'fin_real_s'})


def canales_marcados(crisis, edf_de, progreso=lambda x, **k: x):
    """Por crisis: % de canales marcados en los primeros VENTANA_INICIO_S segundos y en toda la crisis.

    Parámetros:
        crisis: tabla de con_inicio_real(). edf_de: {fichero: ruta} de indice_edf(). progreso: p. ej. tqdm.
    """
    filas = []
    for fichero, del_fichero in progreso(crisis.groupby('file'), desc='Leyendo anotaciones'):
        ruta = edf_de[fichero]
        en_montaje = 20 if ruta.parent.name.endswith('_a') else 22       # los montajes _a no tienen A1 ni A2
        marcas = leer_anotaciones(ruta)
        marcas = marcas[marcas.label != 'bckg']
        for c in del_fichero.itertuples():
            suyas = marcas[(marcas.stop_time > c.inicio_real_s + MARGEN_S) & (marcas.start_time < c.fin_real_s - MARGEN_S)]
            al_inicio = suyas[suyas.start_time <= c.inicio_real_s + VENTANA_INICIO_S]
            filas.append({'crisis_id': c.crisis_id, 'canales_montaje': en_montaje,
                          'canales_inicio_pct': 100 * al_inicio.channel.nunique() / en_montaje,
                          'canales_toda_pct': 100 * suyas.channel.nunique() / en_montaje})
    return pd.DataFrame(filas)


def pistas(crisis):
    """La pista de cada crisis (POCOS, TODOS, PEGADA o ''). No mira lo que dice el modelo."""
    gn, cf = crisis.clase_tang == 'GN', crisis.clase_tang == 'CF'
    pegada = gn & crisis.tipo_previo.isin(['fnsz', 'cpsz', 'spsz']) & (crisis.hueco_previo_s <= PEGADA_S)
    return pd.Series(np.select([gn & (crisis.canales_inicio_pct <= GN_POCOS_CANALES_PCT), pegada,
                                cf & (crisis.canales_inicio_pct >= CF_CASI_TODOS_PCT)], [POCOS, PEGADA, TODOS], ''),
                     index=crisis.index)


def paciente_en_letras(numero):
    """El paciente de la versión 1.5.2 en la 2.0.6: el mismo número, escrito con letras (a = 0 ... z = 25). 258 -> aaaaaajy"""
    numero, letras = int(numero), ''
    for _ in range(8):
        numero, resto = divmod(numero, 26)
        letras = chr(ord('a') + resto) + letras
    return letras


def revision_de_tang(inventario):
    """Las 27 crisis que el neurólogo de Tang vio focales y a cuál corresponden hoy (crisis_id vacío: no localizada).

    Casa si son el mismo paciente, sesión y fichero, y los tiempos se solapan al menos la mitad de la más corta.
    """
    lista = pd.read_csv(RUTA_REVISION_TANG)
    partes = lista['File Name'].str.extract(r'/(\d{8})_(s\d+)_(t\d+)\.edf$')
    inv = inventario.sort_values(['file', 'start']).reset_index(drop=True)
    inv['crisis_id'] = inv.file + '_c' + inv.groupby('file').cumcount().map('{:02d}'.format)
    filas = []
    for (numero, sesion, token), desde, hasta in zip(partes.itertuples(index=False), lista['Seizure Start (sec)'],
                                                     lista['Seizure End (sec)']):
        paciente = paciente_en_letras(numero)
        hoy = inv[inv.file == f'{paciente}_{sesion}_{token}']
        solape = np.minimum(hoy.stop, hasta) - np.maximum(hoy.start, desde)
        hoy = hoy[solape >= 0.5 * np.minimum(hoy.stop - hoy.start, hasta - desde)]
        una = hoy.iloc[0] if len(hoy) == 1 else None
        filas.append({'patient': paciente, 'file': f'{paciente}_{sesion}_{token}', 'inicio_tang_s': desde, 'fin_tang_s': hasta,
                      'crisis_id': '' if una is None else una.crisis_id, 'inicio_hoy_s': np.nan if una is None else una.start,
                      'fin_hoy_s': np.nan if una is None else una.stop, 'etiqueta_hoy': '' if una is None else una.label})
    return pd.DataFrame(filas)


def hoja_ciega(candidatas, n_por_grupo=20, max_por_paciente=2, semilla=42):
    """(hoja, clave) para que un neurólogo revise crisis sin saber su etiqueta ni qué dijo el modelo.

    Mitad crisis en las que el modelo lleva la contraria a la etiqueta con más seguridad, y mitad de control, en las que
    coinciden. Como mucho max_por_paciente por paciente y grupo, y barajadas.

    Parámetros:
        candidatas: una fila por crisis con crisis_id, patient, file, inicio_real_s, fin_real_s, clase_tang, prediccion, acierto
            y seguridad (la probabilidad de lo que dice el modelo).
    """
    contraria = candidatas[~candidatas.acierto].sort_values('seguridad', ascending=False)
    coincide = candidatas[candidatas.acierto].sample(frac=1, random_state=semilla)
    # Los controles, con el mismo reparto de clases que las contrarias: si no, la clase chivaría el grupo
    contraria = contraria.groupby('patient').head(max_por_paciente).head(n_por_grupo)
    coincide = coincide.groupby('patient').head(max_por_paciente)
    control = pd.concat([coincide[coincide.clase_tang == c].head(n) for c, n in contraria.clase_tang.value_counts().items()])
    clave = pd.concat([contraria.assign(grupo='el modelo lleva la contraria'), control.assign(grupo='control')])
    clave = clave.sample(frac=1, random_state=semilla).reset_index(drop=True)
    clave.insert(0, 'numero', np.arange(1, len(clave) + 1))
    hoja = clave[['numero', 'file', 'inicio_real_s', 'fin_real_s']].round(1).assign(
        **{'focal / generalizada / no se puede saber': '', 'seguridad (1-5)': '', 'notas': ''})
    return hoja, clave[['numero', 'crisis_id', 'patient', 'grupo', 'clase_tang', 'prediccion', 'seguridad']]
