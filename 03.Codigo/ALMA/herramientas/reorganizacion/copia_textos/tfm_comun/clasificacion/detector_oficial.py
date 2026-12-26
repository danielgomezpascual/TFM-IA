"""Las alarmas del detector OFICIAL de 🏥 TUSZ (Fase 3) en una partición, para clasificar desde ellas (F04.07 y F04.08).

Motivo para cambiar: que cambie de dónde se sacan las alarmas del detector o cuál es el detector oficial.

El detector oficial es el que dio la nota de la Fase 3 (F03.12.TUSZ): la mezcla DCRNN + XGBoost reentrenados con casi
crisis (F03.10.TUSZ), con la cadena de F03.08.TUSZ (artefactos + retroalimentación) y la regla de ≤ 12 falsas alarmas al
día. No se entrena nada:
    - 🟡 dev: se rehacen las alarmas con las notas guardadas por F03.10.TUSZ y la regla de F03.08.TUSZ, exactamente como
      en F03.08 (la escala de la mezcla, con las propias notas de 🟡 dev). Se comprueba que salen las mismas crisis
      detectadas y falsas alarmas que guardó F03.08.
    - 🟢 eval: se LEEN las alarmas que guardó el examen final de la detección (F03.12.TUSZ). Así son exactamente las de
      la nota oficial.
"""

import json

import numpy as np
import pandas as pd

from tfm_comun.deteccion.continuo.alarmas import ReferenciaRangos, medir, mezcla, ordenar
from tfm_comun.deteccion.continuo.fuente import notas_continuo
from tfm_comun.deteccion.continuo.reducir.cadena import generador_con_cambios, nota_con_cambios
from tfm_comun.entorno.rutas import carpeta_corpus

CARPETA_CONTINUO = '06_continuo'          # F03.06.TUSZ: crisis de 🟡 dev y clips en continuo (clips/dev, clips/eval)
CARPETA_REGLA = '08_falsas_alarmas'       # F03.08.TUSZ: la regla y la cadena del oficial
CARPETA_EXAMEN = '12_examen_final'        # F03.12.TUSZ: las alarmas del oficial en 🟢 eval


def _leer_json(ruta):
    return json.loads(ruta.read_text(encoding='utf-8'))


def ruta_clips_continuo(corpus='tusz'):
    """La carpeta clips/ del examen en continuo (dentro: dev/ y eval/, un .npy por fichero)."""
    return carpeta_corpus(3, corpus) / CARPETA_CONTINUO / 'clips'


def regla_oficial(corpus='tusz'):
    """regla_reducida_<corpus>.json de F03.08.TUSZ: modelo, cadena, cambios, regla y cifras de 🟡 dev."""
    return _leer_json(carpeta_corpus(3, corpus) / CARPETA_REGLA / f'regla_reducida_{corpus}.json')


def _alarmas_dev(corpus):
    fase3 = carpeta_corpus(3, corpus)
    regla = regla_oficial(corpus)
    ruta_notas, origen = notas_continuo(corpus)
    clips = ordenar(pd.read_csv(ruta_notas, low_memory=False))
    crisis = pd.read_csv(fase3 / CARPETA_CONTINUO / f'crisis_continuo_{corpus}.csv')
    # 1) La nota del oficial: la mezcla de los dos modelos, en la escala de sus notas de 🟡 dev (como F03.08.TUSZ)
    a, b = regla['modelo'].replace('mezcla ', '').split(' + ')
    ref = {m: ReferenciaRangos(clips[f'nota_{m.lower()}']) for m in (a, b)}
    nota = mezcla(clips[f'nota_{a.lower()}'].to_numpy(), clips[f'nota_{b.lower()}'].to_numpy(), ref[a], ref[b])
    # 2) La cadena y la regla de F03.08.TUSZ
    r = regla['regla']
    al = generador_con_cambios(clips, nota, crisis, regla['cambios'])(r['umbral'], r['seguidos'], r['fusion_s'])
    clips = clips.assign(nota_detector=nota_con_cambios(clips, nota, regla['cambios']))     # la nota que ve la regla
    guardado = regla['dev']
    origen = {'notas': origen, 'regla': f'F03.08.TUSZ ({regla["fecha"]})', 'cadena': regla['cadena'],
              'regla_alarma': regla['regla'], 'esperado': {'detectadas': guardado['detectadas'], 'falsas': guardado['falsas']}}
    return clips, crisis, al, origen


def _alarmas_eval(corpus):
    examen = carpeta_corpus(3, corpus) / CARPETA_EXAMEN
    papeles = _leer_json(examen / f'papeles_examen_final_{corpus}.json')
    assert papeles.get('abierto'), 'El examen final de la detección (F03.12.TUSZ) no se ha abierto: no hay alarmas de 🟢 eval.'
    resultados = _leer_json(examen / f'resultados_examen_final_{corpus}.json')
    clips = ordenar(pd.read_csv(examen / f'notas_continuo_eval_{corpus}.csv', low_memory=False))
    crisis = pd.read_csv(examen / f'crisis_continuo_eval_{corpus}.csv')
    al = pd.read_csv(examen / f'alarmas_oficial_eval_{corpus}.csv')[['file', 'inicio_s', 'fin_s', 'aviso_s']]
    criterio = papeles['papeles']['oficial']['criterio']
    oficial = resultados['continuo'][f'oficial {criterio}']
    # La nota que ve la regla (la mezcla de F03.12 con la cadena de F03.08), para elegir el clip con más nota de cada alarma
    cambios = papeles['papeles']['oficial']['cambios']
    clips = clips.assign(nota_detector=nota_con_cambios(clips, clips['nota_mezcla_dcrnn__xgboost'].to_numpy(), cambios))
    r = oficial['regla']
    rehechas = generador_con_cambios(clips, clips['nota_mezcla_dcrnn__xgboost'].to_numpy(), crisis, cambios)(
        r['umbral'], r['seguidos'], r['fusion_s'])
    iguales = len(rehechas) == len(al) and np.allclose(rehechas[['inicio_s', 'fin_s']].to_numpy(float),
                                                       al.sort_values(['file', 'inicio_s'])[['inicio_s', 'fin_s']].to_numpy(float))
    origen = {'notas': f'F03.12.TUSZ (abierto el {papeles["abierto"]})', 'regla': criterio,
              'regla_alarma': oficial['regla'], 'huella_papeles': papeles['huella'],
              'esperado': {'detectadas': oficial['detectadas'], 'falsas': oficial['falsas']},
              'alarmas_rehechas_iguales': bool(iguales)}
    return clips, crisis, al, origen


def alarmas_oficiales(particion, corpus='tusz'):
    """Las alarmas del detector oficial en 🟡 dev o en 🟢 eval, ya medidas frente a las crisis anotadas.

    Devuelve un diccionario:
        clips     los clips en continuo de la partición (file, clip_desde_s, segundos_validos, ruta_clips, fila...) y
                  nota_detector: la nota de cada clip tal como la ve la regla (después de la cadena de F03.08)
        crisis    las crisis anotadas (file, crisis_id, inicio_s, fin_s, tipo...)
        alarmas   una fila por alarma (file, inicio_s, fin_s, aviso_s, falsa)
        por_crisis  una fila por crisis: si se detectó y con qué retraso
        cifras    crisis, detectadas, falsas alarmas y falsas cada 24 h
        origen    de qué notebooks sale y qué cifras se esperaban (para comprobarlo)
    """
    clips, crisis, al, origen = {'dev': _alarmas_dev, 'eval': _alarmas_eval}[particion](corpus)
    horas = float(clips.segundos_validos.sum() / 3600)
    cifras, por_crisis, al = medir(al, crisis, horas)
    return {'particion': particion, 'clips': clips, 'crisis': crisis, 'alarmas': al, 'por_crisis': por_crisis,
            'cifras': {**cifras, 'horas': horas}, 'origen': origen}


def coincide_con_lo_guardado(detector):
    """True si las crisis detectadas y las falsas alarmas son las que guardó su notebook de la Fase 3."""
    esperado, c = detector['origen']['esperado'], detector['cifras']
    iguales = detector['origen'].get('alarmas_rehechas_iguales', True)
    return c['detectadas'] == esperado['detectadas'] and c['falsas'] == esperado['falsas'] and iguales
