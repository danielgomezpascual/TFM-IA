"""La versión definitiva de la detección en 🟢 eval (F04.21.TUSZ, cuarta y última apertura).

Motivo para cambiar: que cambie cómo se aplican los detectores de los pliegues a pacientes nuevos o cómo se resume.

    Escala               -> la mezcla red + XGBoost como rango frente a las notas de los pliegues: el listón no se mueve.
    modelos_xgb()        -> los 5 XGBoost de F04.18.TUSZ: se leen o, si no están, se rehacen y se guardan.
    notas_fichero()      -> las notas de los 5 detectores en un EDF entero, leyéndolo una sola vez.
    recorrer()           -> todos los pacientes, uno a uno (se puede parar y seguir).
    examinar_detectores()-> los 5 detectores con su regla, en un uso; la nota es la media.
    por_pacientes(), intervalos(), lectura() -> la tabla por paciente, los intervalos y qué se dice según salga.
    retraso()            -> cuánto tarda el aviso propio.
    curva()              -> episodios y falsas moviendo solo el listón (para entender; no elige nada).
"""

import json

import numpy as np
import pandas as pd

from tfm_comun.deteccion.ausencias.senal import limpiar_edf
from tfm_comun.deteccion.calma.red import _por_pacientes, _preparar_carpeta, clips_y_fondo
from tfm_comun.deteccion.continuo.alarmas import ReferenciaRangos, segundos_por_fichero
from tfm_comun.deteccion.continuo.examen_turnos import examinar, preparar_examen
from tfm_comun.deteccion.continuo.marcas_parametros import MARGEN_AVISO_S
from tfm_comun.deteccion.continuo.parametros import HORAS_DIA, SALTO_S
from tfm_comun.deteccion.continuo.recorrer import cortes_salto
from tfm_comun.deteccion.examen_final import parametros as EF
from tfm_comun.deteccion.modelo_general import puntuar as puntuar_xgb
from tfm_comun.deteccion.parametros import SEMILLA_DETECCION
from tfm_comun.deteccion.ritmo.recorrer import medidas_continuo, ventanas_fichero
from tfm_comun.linea_base.medidas_clip import medidas_de_clips
from tfm_comun.prediccion.modelos import xgboost_arboles
from tfm_comun.red.clips.en_memoria import ClipsEnMemoria
from tfm_comun.red.general.parametros import LOTE_PUNTUAR
from tfm_comun.red.por_nino.entrenar import puntuar as puntuar_red
from tfm_comun.senal.remuestreo import FS_OBJETIVO


class Escala:
    """La nota de A (0-1) de cualquier clip, medida contra las notas de los pliegues. En los propios pliegues da
    exactamente continuo/liston.nota_examen() con peso 1/2: la misma nota con la que se eligieron las reglas."""

    def __init__(self, red, xgb):
        self.red, self.xgb = ReferenciaRangos(red), ReferenciaRangos(xgb)
        self.ordenadas = np.sort(self._mezcla(red, xgb))

    def _mezcla(self, red, xgb):
        return self.red.nota(0.5 * self.red.rango(red) + 0.5 * self.xgb.rango(xgb)).astype(np.float32).astype(float)

    def nota(self, red, xgb):
        return np.searchsorted(self.ordenadas, self._mezcla(red, xgb), side='right') / len(self.ordenadas)


def modelos_xgb(carpeta, pliegues, ajustes, huella, entrenar):
    """({pliegue: modelo}, cuántos se han leído). entrenar: función pliegue -> modelo, solo para los que falten."""
    carpeta.mkdir(parents=True, exist_ok=True)
    huella, ruta_huella = json.loads(json.dumps(huella, default=str)), carpeta / 'huella.json'
    if not (ruta_huella.exists() and json.loads(ruta_huella.read_text(encoding='utf-8')) == huella):
        for viejo in carpeta.glob('xgb_pliegue_*.json'):
            viejo.unlink()
        ruta_huella.write_text(json.dumps(huella, indent=4, ensure_ascii=False), encoding='utf-8')
    modelos, leidos = {}, 0
    for k in pliegues:
        ruta = carpeta / f'xgb_pliegue_{k}.json'
        if ruta.exists():
            modelos[k] = xgboost_arboles.crear(ajustes, SEMILLA_DETECCION)
            modelos[k].load_model(ruta)
            leidos += 1
        else:
            modelos[k] = entrenar(k)
            modelos[k].save_model(ruta)
    return modelos, leidos


def notas_fichero(senal, redes, modelos, fondo_global, normalizacion, dispositivo, por_parte=2000):
    """Un EDF entero: clip_desde_s, segundos_validos y las columnas red_<k> y xgb_<k> de cada detector k.

    redes: {k: {'redes', 'globales'}} de calma/red.entrenar_red(). modelos: {k: XGBoost}. Es la cuenta de F04.18 y F04.19.TUSZ.
    """
    cortes = cortes_salto(senal.shape[1] / FS_OBJETIVO)
    t = pd.DataFrame({'clip_desde_s': cortes.desde_s.to_numpy(float), 'segundos_validos': cortes.segundos_validos.to_numpy(float)})
    if len(t) == 0:
        return t.assign(**{f'{m}_{k}': np.empty(0) for k in redes for m in ('red', 'xgb')})
    clips, fondo = clips_y_fondo(senal, t.clip_desde_s, t.segundos_validos, fondo_global)
    # 1) XGBoost: las 160 medidas y las 434 de ritmo y evolución
    m = np.concatenate([medidas_de_clips(clips[i:i + por_parte], normalizacion) for i in range(0, len(clips), por_parte)]).astype(np.float32)
    x = np.concatenate([m, medidas_continuo(t.assign(file='f'), m, {'f': ventanas_fichero(senal)})], axis=1)
    # 2) La red: la media de sus semillas, con la normalización de su pliegue
    filas = pd.DataFrame({'patient': 'x', 'clase': 'interictal', 'peso': 1.0, 'segundos': t.segundos_validos})
    for k, r in redes.items():
        datos = ClipsEnMemoria(clips, filas, 'ictal', 'global', dispositivo, en_dispositivo=False, globales=r['globales'], fondo=fondo, entrada='eeg_y_fondo')
        t[f'red_{k}'] = np.round(np.mean([puntuar_red(red, datos, np.arange(len(t)), LOTE_PUNTUAR) for red in r['redes']], axis=0), 5)
        t[f'xgb_{k}'] = np.round(puntuar_xgb(modelos[k], x), 5)
    return t


def recorrer(ficheros, redes, modelos, fondo_global, normalizacion, dispositivo, carpeta, huella, progreso=None):
    """Las notas de todos los pacientes: <paciente>.csv. Si se corta, sigue por donde iba. Devuelve (errores, minutos)."""
    _preparar_carpeta(carpeta, huella)

    def hacer(paciente, g):
        partes = [notas_fichero(limpiar_edf(f.ruta_edf)[0], redes, modelos, fondo_global, normalizacion, dispositivo).assign(patient=paciente, file=f.file)
                  for f in g.sort_values('file').itertuples(index=False)]
        pd.concat(partes, ignore_index=True).to_csv(carpeta / f'{paciente}.csv', index=False)

    return _por_pacientes(ficheros, carpeta, hacer, progreso)


def preparar_detectores(clips, notas, crisis, al_b, fusion_s):
    """{k: examen del detector k en todo 🟢 eval}. clips: ordenados. notas: {k: nota de A en la escala de los pliegues}."""
    return {k: preparar_examen(clips.assign(pliegue=0), nota, crisis, al_b, fusion_s, SALTO_S) for k, nota in notas.items()}


def retraso(al, episodios):
    """Segundos (mediana) desde que empieza el episodio hasta su aviso propio; un aviso algo antes cuenta como negativo."""
    m = episodios[['file', 'crisis_id', 'inicio_s', 'fin_s']].merge(al[['file', 'inicio_s', 'fin_s', 'aviso_s']], on='file', suffixes=('', '_al'))
    m = m[(m.inicio_s_al < m.fin_s) & (m.fin_s_al > m.inicio_s) & (m.aviso_s >= m.inicio_s - MARGEN_AVISO_S)]
    return float((m.aviso_s - m.inicio_s).groupby(m.crisis_id).min().median())


def examinar_detectores(examenes, reglas, cuidador, semillas, veces_azar=0):
    """Los 5 detectores, cada uno con la regla de su turno. reglas: {k: regla}.

    Devuelve un dict: 'cifras' (la media), 'por_detector' (una fila por detector), 'propio' (por episodio, en qué parte de
    los detectores avisó) y 'falsas' (por fichero, media de los detectores).
    """
    cifras, propios, falsas = {}, [], []
    for k, examen in examenes.items():
        r = [examinar(examen, {0: reglas[k]}, cuidador, i, veces_azar=veces_azar if i == 0 else 0) for i in semillas]
        cifras[k] = pd.DataFrame([{**x['cifras'], 'retraso mediano (s)': retraso(x['alarmas'], examen['episodios'])} for x in r]).mean()
        propios.append(np.mean([x['propio'] for x in r], axis=0))
        falsas += [x['alarmas'][x['alarmas'].falsa.astype(bool)].file.value_counts() / (len(semillas) * len(examenes)) for x in r]
    tabla = pd.DataFrame(cifras).T
    return {'cifras': tabla.mean().to_dict(), 'por_detector': tabla, 'propio': np.mean(propios, axis=0), 'falsas': pd.concat(falsas).groupby(level=0).sum()}


def por_pacientes(clips, episodios, propio, falsas):
    """Una fila por paciente: horas, episodios, avisados y falsas (con decimales: son medias de los detectores)."""
    de = clips.drop_duplicates('file').set_index('file').patient
    segundos = segundos_por_fichero(clips)
    t = pd.DataFrame({'horas': segundos.groupby(segundos.index.map(de)).sum() / 3600})
    t['episodios'] = episodios.groupby('patient').size()
    t['avisados'] = pd.Series(np.asarray(propio, float)).groupby(episodios.patient.to_numpy()).sum()
    t['falsas'] = falsas.groupby(falsas.index.map(de)).sum() if len(falsas) else 0.0
    return t.fillna(0.0).rename_axis('patient')


def _resumir(m):
    """Episodios (%), media por paciente (%) y falsas / 24 h de muchos sorteos a la vez. m: (sorteos, pacientes, 4 columnas)."""
    horas, n, avisados, falsas = (m[..., i] for i in range(4))
    parte = np.where(n > 0, avisados / np.maximum(n, 1), np.nan)
    return {'episodios (%)': 100 * avisados.sum(-1) / n.sum(-1), 'media por paciente (%)': 100 * np.nanmean(parte, axis=-1),
            'falsas / 24 h': HORAS_DIA * falsas.sum(-1) / horas.sum(-1)}


def intervalos(tabla, otra=None, veces=EF.VECES_INTERVALO, semilla=0):
    """{cifra: (valor, desde, hasta)} al 95 %, sorteando pacientes. Con `otra` (mismos pacientes), la diferencia tabla - otra."""
    columnas = ['horas', 'episodios', 'avisados', 'falsas']
    s = np.random.default_rng(semilla).integers(0, len(tabla), (veces, len(tabla)))
    s = s[(tabla.episodios.to_numpy()[s] > 0).any(axis=1)]                     # un sorteo sin crisis no dice nada
    valores = lambda t: (_resumir(t[columnas].to_numpy(float)[None]), _resumir(t[columnas].to_numpy(float)[s]))
    valor, sorteos = valores(tabla)
    if otra is not None:
        v2, s2 = valores(otra.loc[tabla.index])
        valor, sorteos = {c: valor[c] - v2[c] for c in valor}, {c: sorteos[c] - s2[c] for c in sorteos}
    return {c: (float(valor[c][0]), *(float(x) for x in np.quantile(sorteos[c], [.025, .975]))) for c in valor}


def lectura(eval_, pliegues, max_falsas):
    """Qué se dice según salga (escrito antes de abrir). eval_: intervalos(); pliegues: las cifras de F04.19.TUSZ."""
    valor, desde, hasta = eval_['episodios (%)']
    antes, falsas = pliegues['episodios (%)'], eval_['falsas / 24 h'][0]
    episodios = 'peor que en los pliegues' if hasta < antes else 'mejor que en los pliegues' if desde > antes else 'se confirma'
    return {'episodios': episodios, 'falsas': 'dentro del límite' if falsas <= max_falsas else 'por encima del límite'}


def curva(examenes, reglas, umbrales):
    """Episodios y falsas moviendo SOLO el listón (los segundos seguidos, los de cada turno). Sin marcas, media de los detectores."""
    filas = []
    for u in umbrales:
        r = [examinar(e, {0: {**reglas[k], 'umbral': u, 'sube': 0.0, 'baja': 0.0}})['cifras'] for k, e in examenes.items()]
        filas.append({'umbral': u, **{c: float(np.mean([x[c] for x in r])) for c in ('episodios (%)', 'falsas / 24 h')}})
    return pd.DataFrame(filas)


def curva_pliegues(rejilla, reglas, umbrales):
    """Lo mismo en los pliegues, sumando de la rejilla 'sin marcas' de F04.19.TUSZ (cada pliegue, con los segundos de su turno)."""
    filas = []
    for u in umbrales:
        t = pd.concat([rejilla[(rejilla.pliegue == k) & np.isclose(rejilla.umbral, u) & np.isclose(rejilla.seguidos, r['seguidos'])] for k, r in reglas.items()])
        assert len(t) == len(reglas), f'Falta el listón {u} en la rejilla de F04.19.TUSZ.'
        filas.append({'umbral': u, 'episodios (%)': 100 * t.avisadas.sum() / t.crisis.sum(), 'falsas / 24 h': HORAS_DIA * t.falsas.sum() / t.horas.sum()})
    return pd.DataFrame(filas)
