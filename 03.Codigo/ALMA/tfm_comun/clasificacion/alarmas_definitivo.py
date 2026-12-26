"""Las alarmas del detector DEFINITIVO de 🏥 TUSZ (F04.19 y F04.21), para clasificar desde ellas (F05.17.TUSZ).

Motivo para cambiar: que cambie cuál es el detector definitivo o dónde están sus notas.

No se entrena ni se vuelve a puntuar nada: se leen las notas guardadas y se aplica la regla guardada, en el uso "sin marcas"
(el detector solo, sin que nadie le corrija).
    alarmas_pliegues()  🔵 train + 🟡 dev: a cada paciente lo vigila el detector que no lo vio. Salen las cifras de F04.19.
    alarmas_eval()      🟢 eval: las de los 5 detectores por separado, como en F04.21. ⚠️ Solo con el examen abierto.
(detector_oficial.py da las del detector anterior, con las que se hicieron F05.07, F05.08 y F05.09.)
"""

import json

import pandas as pd

from tfm_comun.deteccion.continuo.alarmas import ordenar
from tfm_comun.deteccion.continuo.examen_turnos import examinar, preparar_examen
from tfm_comun.deteccion.continuo.firma import alarmas_firma, con_firma, leer_medidas
from tfm_comun.deteccion.continuo.liston import nota_examen
from tfm_comun.deteccion.continuo.parametros import FIRMA_B, SALTO_S
from tfm_comun.entorno.rutas import carpeta_corpus

USO = 'sin marcas'
CIFRAS_IGUALES = ('episodios (%)', 'falsas / 24 h', 'ausencias tocadas', 'crisis tocadas, como antes (%)')


def rutas(corpus='tusz'):
    f4, firma = carpeta_corpus(4, corpus), carpeta_corpus(0, corpus) / '02_firma_punta_onda'
    return {'clips': f4 / '06_continuo' / f'notas_continuo_pliegues_{corpus}.csv', 'crisis': f4 / '06_continuo' / f'crisis_continuo_{corpus}.csv',
            'xgb': f4 / '18_ritmo_evolucion' / f'notas_ritmo_{corpus}.csv', 'red': f4 / '19_red_sin_crisis' / f'notas_red_calma_{corpus}.csv',
            'reglas': f4 / '19_red_sin_crisis' / f'red_calma_{corpus}.json', 'regla_firma': f4 / '11_dos_vigilantes' / 'b_firma' / f'regla_vigilantes_{corpus}.json',
            'firma': firma / 'medidas', 'umbral_firma': firma / f'decision_firma_{corpus}.json',
            'notas_eval': f4 / '21_examen_final' / 'notas_pacientes', 'resultados_eval': f4 / '21_examen_final' / f'episodios_eval_{corpus}.csv',
            'crisis_eval': f4 / '12_examen_final_2' / f'crisis_continuo_eval_{corpus}.csv', 'firma_eval': f4 / '12_examen_final_2' / 'firma_eval'}


def _json(ruta):
    return json.loads(ruta.read_text(encoding='utf-8'))


def _reglas(r):
    d = _json(r['reglas'])
    assert d['se_queda'], 'El detector de F04.19.TUSZ ya no es el definitivo.'
    return {int(k): x for k, x in d['reglas'][f'{USO} · ahora'].items()}, d['cifras'][f'{USO} · ahora']


def _firma(r, carpeta, ficheros):
    """Las alarmas del segundo vigilante (la firma de punta-onda) y los segundos con los que se juntan dos alarmas."""
    regla = _json(r['regla_firma'])['regla_dev']['dos vigilantes']
    s = leer_medidas(carpeta)
    s = s[s.file.isin(ficheros)].sort_values(['file', 'segundo_s']).reset_index(drop=True)
    s['file'] = s.file.cat.remove_unused_categories()
    umbral = float(_json(r['umbral_firma'])['umbral_sincronia']['pliegues'])
    return alarmas_firma(s, con_firma(s, FIRMA_B, umbral), int(regla['seguidos_b']), float(regla['fusion_s'])), float(regla['fusion_s'])


def alarmas_pliegues(corpus='tusz'):
    """{'alarmas', 'crisis' (con su inicio y su fin), 'cifras', 'esperadas'} en 🔵 train + 🟡 dev."""
    r = rutas(corpus)
    clips = ordenar(pd.read_csv(r['clips'], usecols=['patient', 'session', 'file', 'pliegue', 'clip_desde_s', 'segundos_validos']))
    for fuente in ('xgb', 'red'):
        clips = clips.merge(pd.read_csv(r[fuente]), on=['file', 'clip_desde_s'], how='left', validate='one_to_one')
    assert clips[['xgb_ritmo', 'red_calma']].notna().all().all(), 'A algún clip le falta su nota de F04.18 o F04.19.TUSZ.'
    ficheros = set(clips.file)
    crisis = pd.read_csv(r['crisis'])
    crisis = crisis[crisis.file.isin(ficheros)].reset_index(drop=True)
    al_b, fusion_s = _firma(r, r['firma'], ficheros)
    reglas, esperadas = _reglas(r)
    nota = nota_examen(clips, (clips.red_calma.to_numpy(float), clips.xgb_ritmo.to_numpy(float)), 0.5)
    e = examinar(preparar_examen(clips, nota, crisis, al_b, fusion_s, SALTO_S), reglas)
    return {'alarmas': e['alarmas'], 'crisis': crisis, 'cifras': e['cifras'], 'esperadas': esperadas}


def comparar_cifras(detector):
    """Las cifras rehechas y las guardadas, para comprobar que son las mismas alarmas."""
    t = pd.DataFrame({'ahora': {c: detector['cifras'][c] for c in CIFRAS_IGUALES}, 'guardada': {c: detector['esperadas'][c] for c in CIFRAS_IGUALES}})
    return t.assign(igual=(t.ahora - t.guardada).abs() < 0.01)


def alarmas_eval(corpus='tusz'):
    """({detector: alarmas}, crisis, episodios avisados (%)) en 🟢 eval. Con las notas que dejó F04.21.TUSZ."""
    from tfm_comun.deteccion.examen_final.definitivo import Escala
    r = rutas(corpus)
    clips = ordenar(pd.concat([pd.read_csv(f) for f in sorted(r['notas_eval'].glob('*.csv'))], ignore_index=True))
    crisis = pd.read_csv(r['crisis_eval'])
    al_b, fusion_s = _firma(r, r['firma_eval'], set(clips.file))
    pliegues = pd.read_csv(r['red']).merge(pd.read_csv(r['xgb']), on=['file', 'clip_desde_s'], validate='one_to_one')
    escala = Escala(pliegues.red_calma.to_numpy(float), pliegues.xgb_ritmo.to_numpy(float))
    salida, cifras = {}, []
    for k, regla in _reglas(r)[0].items():
        nota = escala.nota(clips[f'red_{k}'].to_numpy(float), clips[f'xgb_{k}'].to_numpy(float))
        e = examinar(preparar_examen(clips.assign(pliegue=0), nota, crisis, al_b, fusion_s, SALTO_S), {0: regla})
        salida[k] = e['alarmas']
        cifras.append(e['cifras']['episodios (%)'])
    return salida, crisis, sum(cifras) / len(cifras)
