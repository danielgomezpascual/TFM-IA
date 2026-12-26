"""
Los modelos que puntúan el examen en continuo con salto (F04.06.TUSZ): los de cada examen ('dev' y cada pliegue),
recuperados SIN elegir nada nuevo, y la comprobación de que son los mismos que en su notebook.

Motivo para cambiar: que cambie qué modelos entran en el continuo o cómo se recuperan.

    - XGBoost (F04.02.TUSZ): no se guardó el modelo, pero es determinista (semilla 42): se vuelve a entrenar IGUAL
      con la receta de su peldaño (escalera/examen.examen_escalon(): E0 = 160 medidas; E1 = + 80 de lo normal).
      Sus notas del examen normal se comparan con las guardadas en F04.02.TUSZ.
    - DCRNN (F04.05.TUSZ): se leen sus redes guardadas (3 semillas por examen) con red/general/examen.redes_de_examen().
      La media y la desviación de la normalización 'global' salen de los clips de entrenamiento de cada examen; d4 y d5
      aprenden con las mismas filas, así que se calculan una vez por examen y se comparten.
"""

import numpy as np

from tfm_comun.deteccion.conjuntos import conjunto
from tfm_comun.deteccion.escalera.examen import examen_escalon
from tfm_comun.red.clips.carga import cargar_lfft
from tfm_comun.red.clips.normalizar import estadisticos_globales
from tfm_comun.red.general.examen import redes_de_examen
from tfm_comun.red.general.parametros import ARQUITECTURA_DCRNN, PELDANOS_DCRNN, SEMILLAS
from tfm_comun.red.general.puntuar import notas_por_partes


def nombre_notas_escalera(receta, semilla=42):
    """El nombre con el que F04.02.TUSZ guardó las notas por pliegues de una receta (escalera/notas_<nombre>_tusz.csv)."""
    return f"{'fondo' if receta['fondo'] else 'clip'}_{'debiles' if receta['debiles'] else 'sin'}_s{semilla}"


def xgboost_continuo(reparto, examenes, recetas, medidas, medidas_fondo, posicion, ruta_clips, ruta_fondo,
                     normalizacion, ajustes, recortadas, recortadas_fondo, progreso=None):
    """Vuelve a entrenar el XGBoost de cada examen y receta, como en F04.02.TUSZ.

    Parámetros:
        examenes: ['dev', 'pliegue_0', ...]. recetas: {nombre: {'fondo': bool, 'debiles': bool}}.
        El resto, los mismos objetos que en F04.02.TUSZ (medidas de linea_base/almacen.py, medidas_fondo de
        escalera/medidas.py, las tablas de recortadas...).
    Devuelve: (modelos, notas): {(examen, nombre): modelo} y {(examen, nombre): notas del examen normal}.
    """
    modelos, notas = {}, {}
    trabajos = [(e, n) for e in examenes for n in recetas]
    for examen, nombre in (trabajos if progreso is None else progreso(trabajos, desc='XGBoost', leave=False)):
        notas[(examen, nombre)], modelos[(examen, nombre)], _ = examen_escalon(
            reparto, examen, recetas[nombre], medidas, medidas_fondo, posicion, ruta_clips, ruta_fondo, normalizacion,
            ajustes, recortadas, recortadas_fondo)
    return modelos, notas


def diferencia_xgboost(notas, guardadas):
    """Diferencia máxima entre las notas de ahora y las guardadas en F04.02.TUSZ (mismos clips). NaN si no hay."""
    g = guardadas.drop_duplicates('id_clip').set_index('id_clip').nota
    comunes = notas[notas.id_clip.isin(g.index)]
    if comunes.empty:
        return np.nan
    return float(np.abs(comunes.nota.to_numpy() - g.loc[comunes.id_clip].to_numpy()).max())


def redes_continuo(reparto, examenes, peldanos, ruta_clips, dispositivo, ruta_f0305, base_huella, etiqueta_fondo,
                   progreso=None):
    """Las redes ya entrenadas de cada examen y peldaño de F04.05.TUSZ.

    Devuelve: {(examen, peldaño): {'redes': [...], 'globales': (media, desv), 'entrada': 'eeg' | 'eeg_y_fondo',
    'fondo': bool}}. Solo peldaños sin preentreno y con normalización 'global' (los de la opción B: d4 y d5).
    """
    for p in peldanos:
        r = PELDANOS_DCRNN[p]
        assert r['normalizacion'] == 'global' and r['preentreno'] is None, \
            f'{p}: este examen en continuo solo sabe leer peldaños sin preentreno y con normalización global.'
    salida = {}
    for examen in (examenes if progreso is None else progreso(examenes, desc='redes', leave=False)):
        entreno, _ = conjunto(reparto, examen)
        globales = estadisticos_globales(cargar_lfft(entreno.reset_index(drop=True), ruta_clips))
        for p in peldanos:
            r = PELDANOS_DCRNN[p]
            redes, _ = redes_de_examen(reparto, examen, ruta_clips, dispositivo, ruta_f0305 / 'redes' / p, base_huella,
                                       ARQUITECTURA_DCRNN, r['normalizacion'], SEMILLAS, ajustes=r['ajustes'],
                                       fraccion_validacion=r['fraccion_validacion'], fondo=r.get('fondo', False),
                                       debiles=r.get('debiles', False), etiqueta_fondo=etiqueta_fondo, globales=globales)
            salida[(examen, p)] = {'redes': redes, 'globales': globales, 'fondo': bool(r.get('fondo', False)),
                                   'entrada': 'eeg_y_fondo' if r.get('fondo', False) else 'eeg'}
    return salida


def diferencia_redes(redes, muestra, guardadas, ruta_clips, ruta_fondo, dispositivo):
    """Vuelve a puntuar unos clips del examen normal con unas redes y compara con las notas guardadas en F04.05.TUSZ.

    Parámetros:
        redes: un valor de redes_continuo(). muestra: filas del examen normal (filas_examinar()) de ESE examen.
        guardadas: notas_<peldaño>_tusz.csv de F04.05.TUSZ, filtradas a ese examen.
    Devuelve: la diferencia máxima (NaN si no hay clips comunes).
    """
    g = guardadas.drop_duplicates('id_clip').set_index('id_clip').nota
    muestra = muestra[muestra.id_clip.isin(g.index)].reset_index(drop=True)
    if muestra.empty:
        return np.nan
    nota = notas_por_partes(redes['redes'], muestra, ruta_clips, 'global', dispositivo, globales=redes['globales'],
                            ruta_fondo=ruta_fondo if redes['fondo'] else None)
    return float(np.abs(nota - g.loc[muestra.id_clip].to_numpy()).max())


def huella_continuo(base, recetas_xgb, peldanos, ajustes, salto_s, clip_s):
    """Lo que define el examen en continuo: si cambia, se rehace (recorrer.recorrer())."""
    return {**base, 'recetas_xgb': recetas_xgb, 'peldanos': list(peldanos), 'ajustes_xgb': ajustes,
            'salto_s': salto_s, 'clip_s': clip_s, 'version': 'salto_v1'}


def nombres_columnas(nombres_modelos, examen):
    """Las columnas de notas de un examen: {f'nota_{m}_{examen}': f'nota_{m}'}."""
    return {f'nota_{m}_{examen}': f'nota_{m}' for m in nombres_modelos}


def tabla_examen(clips, nombres_modelos, examen):
    """Las filas y columnas de un examen ('pliegues' o 'dev'), con las notas renombradas a nota_<modelo>."""
    columnas = nombres_columnas(nombres_modelos, examen)
    con_nota = clips[list(columnas)].notna().all(axis=1)
    fuera = [c for c in clips.columns if c.startswith('nota_') and c not in columnas]
    return clips.loc[con_nota].drop(columns=fuera).rename(columns=columnas).reset_index(drop=True)


def resumen_pacientes(ficheros, pliegue_de, fuera):
    """Pacientes, ficheros y horas que se recorren, separando los que tenían crisis (reparto) y los que no."""
    t = ficheros.assign(en_reparto=~ficheros.patient.isin(fuera), pliegue=ficheros.patient.map(pliegue_de))
    t['grupo'] = np.where(t.en_reparto, 'en el reparto', 'fuera del reparto')
    return (t.groupby(['split', 'grupo'])
            .agg(pacientes=('patient', 'nunique'), ficheros=('file', 'size'), horas=('edf_dur_s', lambda s: s.sum() / 3600),
                 crisis=('n_seiz_events_bi', 'sum')))
