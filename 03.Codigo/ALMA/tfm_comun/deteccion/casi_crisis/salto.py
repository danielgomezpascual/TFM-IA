"""
Casi crisis con el examen en continuo con salto (F04.09-F04.10.TUSZ, rehechos el 2026-12-15, versión ligera).

Motivo para cambiar: que cambie cómo se eligen, se guardan o se usan las casi crisis con las notas de F04.06.TUSZ.

En sencillo (lo de diciembre, elegir.py y almacen.py, recorría 🔵 train con modelos que YA habían visto a esos
pacientes y guardaba clips de 12 s seguidos; ya no se usa):

    1. elegir_casi_salto(): con las notas de F04.06.TUSZ en los PLIEGUES (cada paciente lo puntúa un modelo que no lo
       vio), los clips 💤 de 🔵 train con la nota del modelo principal en el 1 % más alto, lejos de las crisis, sin
       artefactos, no de pacientes con ausencias; uno por cada 12 s y como mucho 100 por paciente.
    2. extraer_fichero() / guardar_casi_salto(): se vuelve a leer cada EDF con casi crisis, se rehacen sus clips y su
       "lo normal" con la MISMA cuenta que F04.06.TUSZ (recorrer.py) y se quitan los que tocan una descarga dudosa.
       Se guardan en una subcarpeta de los clips y del fondo de F02.05.TUSZ: así se leen como cualquier otro clip
       (red/clips/carga.cargar_lfft y fondo_paciente/clips.cargar_fondo, con 'ruta_clips' y 'fila').
    3. reparto_con_casi_salto(): se añaden al reparto de F02.06.TUSZ como 💤 que entrenan, con el pliegue con el que
       F04.06.TUSZ examinó a su paciente (así nunca entrenan el modelo que examina a ese paciente).
    4. medidas_casi() / ampliar_medidas(): sus 160 (+80) medidas para XGBoost, pegadas a las de F04.02.TUSZ.
    5. redes_casi_continuo() / leer_eleccion(): para que F04.06.TUSZ pueda puntuar con los modelos reentrenados.

Ejemplo cotidiano: los "zorros" (EEG que parece crisis y no lo es) se buscan con un examinador que no conocía al
paciente; si no, saldrían menos y más fáciles.
"""

import json
import time

import numpy as np
import pandas as pd

from tfm_comun.adaptador.disco import guardar_clips
from tfm_comun.deteccion.ausencias.dudosos import descargas_senal, tocan
from tfm_comun.deteccion.ausencias.senal import limpiar_edf
from tfm_comun.deteccion.casi_crisis import parametros as P
from tfm_comun.deteccion.casi_crisis.almacen import huella_casi
from tfm_comun.deteccion.casi_crisis.elegir import distancia_a_crisis
from tfm_comun.deteccion.casi_crisis.reparto import filas_casi
from tfm_comun.deteccion.casi_crisis.variantes import peso_variante
from tfm_comun.deteccion.conjuntos import conjunto
from tfm_comun.deteccion.continuo.parametros import CLIP_S, DESCARTE_INICIO_S
from tfm_comun.deteccion.continuo.recorrer import clips_de_segundos, lfft_segundos_de, picos_de_segundos, por_segundo
from tfm_comun.deteccion.escalera.medidas import medidas_de_fondo
from tfm_comun.fondo_paciente import parametros as PF
from tfm_comun.fondo_paciente.calculo import fondo_causal
from tfm_comun.fondo_paciente.clips import cargar_fondo, fondo_de_clips
from tfm_comun.linea_base.medidas_clip import medidas_de_clips
from tfm_comun.red.clips.carga import cargar_lfft
from tfm_comun.red.clips.normalizar import estadisticos_globales
from tfm_comun.red.general.examen import redes_de_examen
from tfm_comun.red.general.parametros import ARQUITECTURA_DCRNN, PELDANOS_DCRNN, SEMILLAS
from tfm_comun.senal.remuestreo import FS_OBJETIVO

COLUMNAS_CASI_SALTO = ['split', 'patient', 'session', 'file', 'pliegue', 'id_clip', 'ruta_clips', 'fila',
                       'clip_desde_s', 'segundos_validos', 'pico_uv', 'rango', 'distancia_s', 'lado',
                       'fondo_global', 'dif_pico']


# ---------------------------------------------------------------------------------------------------------------------
# 1) Elegir
# ---------------------------------------------------------------------------------------------------------------------

def separar(t, separacion_s=P.SEPARACION_CASI_S):
    """De cada grupo de clips solapados (mismo fichero, a menos de separacion_s), solo el de nota más alta.

    t: candidatas con 'file', 'clip_desde_s' y 'rango'. Se recorren de mayor a menor nota: un clip se queda si está a
    al menos separacion_s de todos los que ya se quedaron en su fichero.
    """
    t = t.sort_values(['rango', 'file', 'clip_desde_s'], ascending=[False, True, True])
    elegidos, quedan = {}, []
    for i, f, d in zip(t.index, t.file.to_numpy(), t.clip_desde_s.to_numpy(float)):
        ya = elegidos.setdefault(f, [])
        if all(abs(d - x) >= separacion_s - 1e-9 for x in ya):
            ya.append(d)
            quedan.append(i)
    return t.loc[quedan]


def elegir_casi_salto(datos, rango, crisis, pacientes_con_ausencias, umbral=P.UMBRAL_RELATIVO_CASI,
                      distancia_s=P.DISTANCIA_CASI_S, max_por_paciente=P.MAX_CASI_POR_PACIENTE,
                      pico_max_uv=P.PICO_MAX_UV, pico_min_uv=P.PICO_MIN_UV):
    """Las casi crisis y cuántas caen en cada filtro.

    Parámetros:
        datos: notas_continuo_pliegues de F04.06.TUSZ (una fila por clip, cualquier orden).
        rango: el rango (0-1) de la nota del modelo principal entre todas las del examen (alarmas.rango_propio), en el
            orden de `datos`. crisis: las crisis de esos ficheros. pacientes_con_ausencias: los que tienen 🟩 absz.
    Devuelve: (casi, embudo): la tabla elegida y una lista de (paso, clips que quedan).
    """
    t = datos.assign(rango=np.asarray(rango, dtype=float))
    embudo = [('clips del examen por pliegues', len(t))]
    t = t[t.split.eq('train')]
    embudo.append(('de pacientes de 🔵 train', len(t)))
    t = t[t.clase.eq('interictal')]
    embudo.append(('💤 (sin nada de crisis dentro)', len(t)))
    t = t[t.rango >= umbral - 1e-12]
    embudo.append((f'nota en el {100 * (1 - umbral):.0f} % más alto', len(t)))
    t = t[t.pico_uv.between(pico_min_uv, pico_max_uv)]
    embudo.append((f'pico entre {pico_min_uv} y {pico_max_uv} µV', len(t)))
    if P.SIN_PACIENTES_CON_AUSENCIAS:
        t = t[~t.patient.isin(pacientes_con_ausencias)]
        embudo.append(('no de pacientes con ausencias', len(t)))
    distancia, lado = distancia_a_crisis(t.reset_index(drop=True), crisis[crisis.file.isin(t.file.unique())])
    t = t.assign(distancia_s=distancia, lado=lado)
    t = t[t.distancia_s > distancia_s]
    embudo.append((f'a más de {distancia_s // 60} min de cualquier crisis', len(t)))
    t = separar(t)
    embudo.append((f'una por cada {P.SEPARACION_CASI_S} s (la de nota más alta)', len(t)))
    t = t.sort_values(['patient', 'rango'], ascending=[True, False]).groupby('patient', sort=False).head(max_por_paciente)
    embudo.append((f'como mucho {max_por_paciente} por paciente', len(t)))
    return t.sort_values(['file', 'clip_desde_s']).reset_index(drop=True), embudo


# ---------------------------------------------------------------------------------------------------------------------
# 2) Rehacer sus clips y guardarlos
# ---------------------------------------------------------------------------------------------------------------------

def extraer_fichero(ruta_edf, desde_s, segundos_validos, fondo_global):
    """Los clips de unos segundos de un EDF, con la MISMA cuenta que F04.06.TUSZ (recorrer.preparar_fichero).

    Devuelve: (lfft (n, 12, 16, 40) float16, fondo (n, 16, 40) float16, usa_global (n,), pico (n,), dudoso (n,)).
    """
    senal, _, _ = limpiar_edf(ruta_edf)
    desde = np.asarray(desde_s, dtype=float)
    validos = np.asarray(segundos_validos, dtype=float)
    lfft_s, energia, pico = por_segundo(senal)
    lfft = clips_de_segundos(lfft_s, energia, desde, validos)
    fondos, _ = fondo_causal(lfft_segundos_de(lfft_s, energia), 60 * PF.MINUTOS_FONDO, PF.PASO_FONDO_S,
                             PF.MIN_HISTORIA_S, PF.DESCARTE_INICIO_S, PF.SUBMUESTREO_S)
    fondo, usa_global = fondo_de_clips(fondos, desde, PF.PASO_FONDO_S, fondo_global)
    dudoso = tocan(desde, CLIP_S, descargas_senal(senal, FS_OBJETIVO, descarte_inicio_s=DESCARTE_INICIO_S))
    return lfft, fondo, usa_global, picos_de_segundos(pico, desde, validos), dudoso


def huella_seleccion(casi):
    """Lo que identifica la selección (qué clips): si cambia, se rehace todo lo guardado."""
    return {'clips': huella_casi(casi.assign(id_clip=casi.file + '_' + casi.clip_desde_s.round(3).astype(str))),
            'version': 'salto_v1', 'carpeta': P.CARPETA_CASI}


def guardar_casi_salto(casi, ruta_edf_de, fondo_global, ruta_clips, ruta_fondo_clips, carpeta_tablas, progreso=None):
    """Rehace y guarda los clips de las casi crisis, paciente a paciente (si se corta, sigue por donde iba).

    Parámetros:
        casi: de elegir_casi_salto(). ruta_edf_de: {fichero: ruta del EDF}. fondo_global: (16, 40) de F02.05.TUSZ.
        ruta_clips: carpeta clips/ de F02.05.TUSZ. ruta_fondo_clips: carpeta fondo_clips/ de F02.05.TUSZ.
        carpeta_tablas: donde se guarda la tabla de cada paciente (y la huella de la selección).
    Los clips van a ruta_clips/CARPETA_CASI/<paciente>.npy y su fondo a ruta_fondo_clips/CARPETA_CASI/<paciente>.npy.
    Devuelve: (tabla de todas, cuántas se quitan por descarga dudosa, errores, minutos).
    """
    inicio = time.perf_counter()
    carpeta_tablas.mkdir(parents=True, exist_ok=True)
    ruta_huella = carpeta_tablas / 'huella.json'
    h = huella_seleccion(casi)
    if not (ruta_huella.exists() and json.loads(ruta_huella.read_text(encoding='utf-8')) == h):
        for viejo in carpeta_tablas.glob('*.csv'):
            viejo.unlink()
        for base in (ruta_clips, ruta_fondo_clips):
            for viejo in (base / P.CARPETA_CASI).glob('*.npy'):
                viejo.unlink()
        ruta_huella.write_text(json.dumps(h, indent=4, ensure_ascii=False), encoding='utf-8')
    tablas, errores = [], []
    grupos = list(casi.groupby('patient', sort=True))
    for paciente, g in (grupos if progreso is None else progreso(grupos, desc='pacientes', unit='paciente')):
        ruta_tabla = carpeta_tablas / f'{paciente}.csv'
        if ruta_tabla.exists():
            tablas.append(pd.read_csv(ruta_tabla))
            continue
        partes, lffts, fondos = [], [], []
        for f, h_f in g.groupby('file', sort=True):
            try:
                lfft, fondo, usa_global, pico, dudoso = extraer_fichero(ruta_edf_de[f], h_f.clip_desde_s.to_numpy(),
                                                                        h_f.segundos_validos.to_numpy(), fondo_global)
            except Exception as error:                       # un EDF roto no para todo: se apunta y se sigue
                errores.append({'patient': paciente, 'file': f, 'error': f'{type(error).__name__}: {error}'})
                continue
            partes.append(h_f.assign(fondo_global=usa_global, dif_pico=np.abs(pico - h_f.pico_uv.to_numpy(float)),
                                     dudoso=dudoso))
            lffts.append(lfft)
            fondos.append(fondo)
        if not partes:
            continue
        t = pd.concat(partes, ignore_index=True)
        lfft, fondo = np.concatenate(lffts), np.concatenate(fondos)
        if P.SIN_DESCARGAS_DUDOSAS:
            quedan = ~t.dudoso.to_numpy(bool)
        else:
            quedan = np.ones(len(t), dtype=bool)
        relativa = f'{P.CARPETA_CASI}/{paciente}.npy'
        t = t.assign(ruta_clips=relativa, fila=-1)
        if quedan.any():
            guardar_clips(ruta_clips / relativa, lfft[quedan])
            guardar_clips(ruta_fondo_clips / relativa, fondo[quedan])
            t.loc[quedan, 'fila'] = np.arange(int(quedan.sum()))
        t['id_clip'] = 'casi_' + t.file + '_' + (t.clip_desde_s * 1000).round().astype(int).map('{:09d}'.format)
        t.to_csv(ruta_tabla, index=False)                    # el último: marca el paciente como hecho
        tablas.append(t)
    todas = pd.concat(tablas, ignore_index=True) if tablas else pd.DataFrame(columns=[*COLUMNAS_CASI_SALTO, 'dudoso'])
    dudosas = int(todas.dudoso.astype(bool).sum()) if len(todas) else 0
    todas = todas[~todas.dudoso.astype(bool)] if P.SIN_DESCARGAS_DUDOSAS else todas
    return (todas[COLUMNAS_CASI_SALTO].reset_index(drop=True), dudosas,
            pd.DataFrame(errores, columns=['patient', 'file', 'error']), (time.perf_counter() - inicio) / 60)


def leer_casi(ruta):
    """La tabla de casi crisis guardada por F04.09.TUSZ (casi_crisis_tusz.csv)."""
    return pd.read_csv(ruta)


# ---------------------------------------------------------------------------------------------------------------------
# 3) El reparto con las casi crisis y su peso
# ---------------------------------------------------------------------------------------------------------------------

def peso_casi(reparto, n_casi, fraccion=P.FRACCION_CASI):
    """El peso de CADA casi crisis para que entre todas se lleven `fraccion` del peso de 🔵 train."""
    return peso_variante(reparto, n_casi, {'fraccion': fraccion})


def reparto_con_casi_salto(reparto, casi, peso):
    """El reparto con las casi crisis añadidas al final como 💤 que entrenan (no se examinan nunca).

    Su pliegue es el que examinó a su paciente en F04.06.TUSZ (columna 'pliegue' de casi): así nunca entrenan al modelo
    que examina a ese paciente. Ojo: los pacientes sin crisis no están en el reparto; sin esto se quedarían sin pliegue
    y entrarían en el entrenamiento de TODOS los pliegues, también del suyo.
    """
    base = reparto.assign(casi_crisis=False)
    nuevas = filas_casi(reparto, casi, peso)
    nuevas['pliegue'] = casi.pliegue.to_numpy(dtype=float)
    for c in ['entrenar', 'usar']:
        nuevas[c] = nuevas[c].astype(bool)
    if 'dudoso' in nuevas:
        nuevas['dudoso'] = False
    return pd.concat([base, nuevas], ignore_index=True)


def parte_del_peso(reparto_casi, examen):
    """Qué parte del peso de entrenamiento de un examen se llevan las casi crisis (0-1)."""
    entreno, _ = conjunto(reparto_casi, examen)
    total = float(entreno.peso.sum())
    return float(entreno.loc[entreno.casi_crisis.astype(bool), 'peso'].sum()) / total if total else np.nan


# ---------------------------------------------------------------------------------------------------------------------
# 4) Las medidas para XGBoost
# ---------------------------------------------------------------------------------------------------------------------

def medidas_casi(casi, ruta_clips, ruta_fondo_clips, normalizacion):
    """Las 160 medidas y las 80 de la diferencia con lo normal de las casi crisis, en su orden."""
    lfft = cargar_lfft(casi, ruta_clips)
    return medidas_de_clips(lfft, normalizacion), medidas_de_fondo(lfft, cargar_fondo(casi, ruta_fondo_clips))


def ampliar_medidas(medidas, medidas_fondo, posicion, casi, m_casi, mf_casi):
    """Las medidas de F04.02.TUSZ con las de las casi crisis pegadas detrás, y su posición por id_clip."""
    nuevas = pd.Series(len(posicion) + np.arange(len(casi)), index=casi.id_clip.to_numpy())
    return (np.concatenate([np.asarray(medidas), m_casi]), np.concatenate([np.asarray(medidas_fondo), mf_casi]),
            pd.concat([posicion, nuevas]))


# ---------------------------------------------------------------------------------------------------------------------
# 5) Los modelos reentrenados, para F04.06.TUSZ
# ---------------------------------------------------------------------------------------------------------------------

def base_huella_casi(base_huella, casi, peso):
    """La base de la huella de las redes reentrenadas: la de F04.05.TUSZ + qué casi crisis y cuánto pesan."""
    return {**base_huella, 'casi_crisis': huella_casi(casi), 'peso_casi': peso}


def redes_casi_continuo(reparto_casi, examenes, ruta_clips, dispositivo, carpeta_redes, base_huella, etiqueta_fondo,
                        nombre='d4_casi', progreso=None):
    """Las redes de d4_doble reentrenadas con casi crisis (F04.10.TUSZ), como modelos.redes_continuo().

    Devuelve: {(examen, nombre): {'redes', 'globales', 'fondo', 'entrada'}}.
    """
    r = PELDANOS_DCRNN[P.MODELOS_CASI[nombre]]
    salida = {}
    for examen in (examenes if progreso is None else progreso(examenes, desc='redes con casi crisis', leave=False)):
        entreno, _ = conjunto(reparto_casi, examen)
        globales = estadisticos_globales(cargar_lfft(entreno.reset_index(drop=True), ruta_clips))
        redes, _ = redes_de_examen(reparto_casi, examen, ruta_clips, dispositivo, carpeta_redes, base_huella,
                                   ARQUITECTURA_DCRNN, r['normalizacion'], SEMILLAS, ajustes=r['ajustes'],
                                   fraccion_validacion=r['fraccion_validacion'], fondo=r.get('fondo', False),
                                   debiles=r.get('debiles', False), etiqueta_fondo=etiqueta_fondo, globales=globales)
        salida[(examen, nombre)] = {'redes': redes, 'globales': globales, 'fondo': bool(r.get('fondo', False)),
                                    'entrada': 'eeg_y_fondo' if r.get('fondo', False) else 'eeg'}
    return salida


def leer_eleccion(ruta):
    """La decisión de F04.10.TUSZ (eleccion_tusz.json), o None si no existe. Solo pasan al continuo si 'listo'."""
    return json.loads(ruta.read_text(encoding='utf-8')) if ruta.exists() else None
