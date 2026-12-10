"""
Las notas de una receta para todos los clips en continuo: el detector general donde aún no hay nada que aprender y el
detector afinado (de cada versión) en las sesiones de examen. Con caché en disco, por paciente.

Motivo para cambiar: que cambie cómo se juntan las notas de cada versión o cómo se guardan para no repetirlas.

Por qué caché: afinar son decenas de entrenamientos pequeños por receta. Se guarda cada paciente al terminar
(parciales/<receta>/<modo>/<paciente>.npz, con su huella). Si se para el notebook, al volver a lanzarlo se sigue
donde se quedó; si cambia algo (parámetros, datos, planes), la huella no coincide y se vuelve a calcular.

Versión que no se puede afinar (añadido el 2026-12-06, al abrir 🟢 eval en F03.12.TUSZ): si en las sesiones con las que
aprende una versión no hay clips de las DOS clases (p. ej. solo crisis, sin EEG normal a más de MARGEN_CRISIS_S), no se
puede afinar nada. Entonces esas sesiones usan el detector GENERAL, como haría la app ("aún no hay con qué aprender").
Es una regla técnica fijada SIN mirar resultados (en 🟡 dev no ocurrió nunca: sus notas no cambian) y se apunta en
info ('sin_afinar').
"""

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from tfm_comun.deteccion.continuo.notas import notas_red, notas_xgboost
from tfm_comun.deteccion.por_paciente import parametros as P
from tfm_comun.deteccion.por_paciente.aprender import filas_red, pesos_equilibrados, posiciones_aprender
from tfm_comun.deteccion.por_paciente.modelos import afinar_redes, afinar_xgboost
from tfm_comun.deteccion.por_paciente.recortes import parejas_con_crisis, recortes
from tfm_comun.linea_base.medidas_clip import medidas_de_clips
from tfm_comun.red.clips.carga import cargar_lfft
from tfm_comun.red.por_nino.almacen_redes import huella

CLAVES_AFINADO = ('red_propia', 'xgb_propio', 'recortes', 'tapado')   # lo que cambia las notas (la memoria no)


@dataclass
class Contexto:
    """Todo lo que hace falta para poner las notas de una receta (se monta una vez en el notebook, §3-§4)."""
    clips: pd.DataFrame                  # continuo de 🟡 dev (pacientes aptos), ordenado, con distancia_crisis_s
    crisis: pd.DataFrame
    ruta_continuo: object                # carpeta clips/ de F03.06.TUSZ
    dispositivo: object
    redes_generales: list                # DCRNN general (una por semilla)
    semillas: tuple
    globales: tuple                      # (media, desviacion) de la DCRNN general
    nota_dcrnn: np.ndarray               # notas generales (F03.10.TUSZ), en el orden de clips
    nota_xgb: np.ndarray
    nota_mezcla: np.ndarray
    carpeta_cache: object
    huella_base: dict
    xgb_general: object = None           # el XGBoost general (solo si alguna receta lo afina)
    ajustes_xgb: dict = field(default_factory=dict)
    normalizacion_xgb: str = 'ninguna'


def nombre_afinado(receta):
    """'general' o 'red+xgb+recortes'...: lo que identifica las notas de una receta (sin la memoria)."""
    partes = [k for k in CLAVES_AFINADO if receta.get(k)]
    return '+'.join(partes) if partes else 'general'


def _huella(ctx, receta, modo, plan):
    return huella({**ctx.huella_base, 'afinado': nombre_afinado(receta), 'modo': modo,
                   'plan': [(s, list(a)) for s, a in zip(plan.session, plan.aprende)],
                   'parametros': {k: getattr(P, k) for k in ['MIN_SEGUNDOS_CRISIS', 'MARGEN_CRISIS_S', 'NOTA_CASI_PROPIA',
                                                             'MAX_INTERICTAL', 'SEMILLA_MUESTRA', 'AJUSTE_RED',
                                                             'ARBOLES_PROPIOS', 'PASO_RECORTE_S',
                                                             'PROBABILIDAD_TAPAR_CANAL']},
                   'semillas': list(ctx.semillas)})


def _clips_que_ensenan(ctx, receta, paciente, aprende):
    """Los clips que enseñan al detector de una versión: (lfft, filas, posiciones de clips reales, n ⚡, n 💤, n recortes).

    filas: las columnas que pide ClipsEnMemoria (aprender.filas_red), con los segundos reales de cada clip.
    """
    c = ctx.clips
    ictal, inter = posiciones_aprender(c, paciente, aprende, ctx.nota_mezcla)
    pos = np.concatenate([ictal, inter])
    lfft = cargar_lfft(c.iloc[pos], ctx.ruta_continuo)
    es_ictal = np.r_[np.ones(len(ictal), bool), np.zeros(len(inter), bool)]
    segundos = c.segundos_validos.to_numpy(float)[pos]
    n_rec = 0
    if receta.get('recortes'):
        dentro = np.flatnonzero((c.patient.to_numpy() == paciente) & c.session.isin(aprende).to_numpy())
        parejas = parejas_con_crisis(c, dentro)
        if len(parejas):
            lp = cargar_lfft(c.iloc[parejas.ravel()], ctx.ruta_continuo)
            lp = lp.reshape(len(parejas), 2, *lp.shape[1:])
            rec, filas_rec = recortes(c, lp, parejas, ctx.crisis)
            if len(rec):
                lfft = np.concatenate([lfft, rec])
                es_ictal = np.r_[es_ictal, np.ones(len(rec), bool)]
                segundos = np.r_[segundos, filas_rec.segundos_validos.to_numpy(float)]
                n_rec = len(rec)
    if es_ictal.all() or not es_ictal.any():
        return None, None, pos, len(ictal), len(inter), n_rec          # falta una clase: no se puede afinar
    filas = filas_red(pd.DataFrame({'patient': np.full(len(es_ictal), paciente), 'segundos_validos': segundos}),
                      es_ictal, pesos_equilibrados(es_ictal))
    return lfft, filas, pos, len(ictal), len(inter), n_rec


def notas_paciente(ctx, receta, modo, plan_paciente, progreso=None):
    """Las notas afinadas de las sesiones de examen de un paciente. Devuelve (posiciones, nota_dcrnn, nota_xgb, info)."""
    paciente = plan_paciente.patient.iloc[0]
    c = ctx.clips
    pos_examen, nd_todas, nx_todas, info = [], [], [], []
    versiones = list(plan_paciente.groupby('version', sort=False))
    for version, g in (versiones if progreso is None else progreso(versiones, leave=False, desc=paciente)):
        inicio = time.perf_counter()
        aprende = tuple(g.aprende.iloc[0])
        examen = np.flatnonzero((c.patient.to_numpy() == paciente) & c.session.isin(g.session).to_numpy())
        lfft, filas, pos_ensenan, n_ictal, n_inter, n_rec = _clips_que_ensenan(ctx, receta, paciente, aprende)
        sin_afinar = filas is None
        es_ictal = None if sin_afinar else (filas.clase == 'ictal').to_numpy()
        # 1) La DCRNN afinada (o la general)
        if receta.get('red_propia') and not sin_afinar:
            prob = P.PROBABILIDAD_TAPAR_CANAL if receta.get('tapado') else 0.0
            redes = afinar_redes(ctx.redes_generales, ctx.semillas, lfft, filas, ctx.globales, ctx.dispositivo, prob)
            nd = notas_red(redes, ctx.globales, c.iloc[examen], ctx.ruta_continuo, 'global', ctx.dispositivo)
            del redes
        else:
            nd = ctx.nota_dcrnn[examen]
        # 2) El XGBoost con árboles propios (o el general)
        if receta.get('xgb_propio') and not sin_afinar:
            assert ctx.xgb_general is not None, 'Falta el XGBoost general en el contexto (§4).'
            x = medidas_de_clips(lfft, ctx.normalizacion_xgb)
            modelo = afinar_xgboost(ctx.xgb_general, x, es_ictal.astype(int), filas.peso.to_numpy(), ctx.ajustes_xgb)
            nx = notas_xgboost(modelo, c.iloc[examen], ctx.ruta_continuo, ctx.normalizacion_xgb)
        else:
            nx = ctx.nota_xgb[examen]
        pos_examen.append(examen)
        nd_todas.append(np.asarray(nd, np.float32))
        nx_todas.append(np.asarray(nx, np.float32))
        solape = int(np.isin(pos_ensenan, examen).sum())        # tiene que ser 0
        info.append({'patient': paciente, 'version': version, 'sesiones_aprende': len(aprende),
                     'sesiones_examen': g.session.nunique(), 'crisis_aprendidas': int(g.crisis_aprendidas.iloc[0]),
                     'clips_ictal': n_ictal, 'clips_interictal': n_inter, 'recortes': n_rec,
                     'clips_examen': len(examen), 'examen_al_afinar': solape, 'sin_afinar': sin_afinar,
                     'segundos': time.perf_counter() - inicio})
    return (np.concatenate(pos_examen), np.concatenate(nd_todas), np.concatenate(nx_todas), pd.DataFrame(info))


def notas_receta(ctx, receta, modo, planes, recalcular=False, progreso=None):
    """Las notas de una receta para TODOS los clips del contexto (en su orden).

    Donde no hay detector propio (sesiones antes de la primera crisis, o recetas sin afinado) quedan las generales.
    Devuelve: (nota_dcrnn, nota_xgb, info): info, una fila por versión afinada (vacía si la receta no afina).
    """
    nd, nx = ctx.nota_dcrnn.copy(), ctx.nota_xgb.copy()
    if not receta.get('red_propia') and not receta.get('xgb_propio'):
        return nd, nx, pd.DataFrame()
    carpeta = ctx.carpeta_cache / nombre_afinado(receta) / modo
    carpeta.mkdir(parents=True, exist_ok=True)
    ids = ctx.clips.id_clip.astype(str).to_numpy()
    infos = []
    grupos = list(planes.groupby('patient', sort=True))
    for paciente, plan in (grupos if progreso is None else progreso(grupos, desc=f'{nombre_afinado(receta)} · {modo}')):
        ruta = carpeta / f'{paciente}.npz'
        codigo = _huella(ctx, receta, modo, plan)
        guardado = np.load(ruta, allow_pickle=True) if ruta.exists() and not recalcular else None
        if guardado is not None and str(guardado['huella']) == codigo:
            pos = pd.Index(ids).get_indexer(guardado['id_clip'])
            assert (pos >= 0).all(), f'{paciente}: clips guardados que ya no están. Vuelve a lanzar con RECALCULAR = True.'
            nd[pos], nx[pos] = guardado['nota_dcrnn'], guardado['nota_xgb']
            infos.append(pd.DataFrame(guardado['info'].tolist()).assign(leido=True))
            continue
        pos, d, x, info = notas_paciente(ctx, receta, modo, plan, progreso)
        nd[pos], nx[pos] = d, x
        np.savez(ruta, huella=codigo, id_clip=ids[pos], nota_dcrnn=d, nota_xgb=x,
                 info=np.array(info.to_dict('records'), dtype=object))
        infos.append(info.assign(leido=False))
    return nd, nx, pd.concat(infos, ignore_index=True) if infos else pd.DataFrame()
