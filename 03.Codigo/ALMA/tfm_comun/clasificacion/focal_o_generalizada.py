"""Las dos ideas para separar mejor focales y generalizadas (F05.21.TUSZ), y la regla para aceptarlas.

Motivo para cambiar: que cambie cómo se juntan estas ideas con el sistema o cuándo se aceptan.

Las ausencias NO se tocan: lo que el sistema llama ausencia sigue siéndolo. Solo cambia la elección entre focal y generalizada, que
se lleva en una "balanza" (lado): positivo = generalizada, negativo = focal, cerca de 0 = duda.
    entrenar(), preguntar()  el especialista en el arranque: un XGBoost por pliegue que solo distingue focal de generalizada
    con_sesion()             la balanza media de esta crisis y las ANTERIORES de la misma sesión
    juntar()                 las notas del sistema con la balanza nueva
    juzgar()                 la regla, fijada el 2026-12-20 ANTES de leer el arranque
"""

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from tfm_comun.clasificacion.especialista_ausencias import AJUSTES
from tfm_comun.clasificacion.juzgar_mejora import diferencia

MEJORA_MINIMA, CANDIDATAS = 0.02, ('sesión', 'arranque', 'arranque y sesión')
NIVEL = 1 - 0.05 / len(CANDIDATAS)                  # más exigente que el 95 %, porque se prueban tres
EMPATE = 0.005                                      # si dos pasan casi iguales, gana la primera de CANDIDATAS (la más sencilla)


def entrenar(clips, x):
    """{pliegue: XGBoost}: cada uno aprende con las focales y generalizadas de los otros cuatro pliegues."""
    modelos, sirve, es = {}, clips.clase_tang.isin(['CF', 'GN']).to_numpy(), (clips.clase_tang == 'GN').to_numpy()
    for k in sorted(int(p) for p in clips.pliegue.unique()):
        a = sirve & (clips.pliegue != k).to_numpy()
        y = es[a].astype(int)
        peso = np.where(y == 1, len(y) / (2 * y.sum()), len(y) / (2 * (len(y) - y.sum())))
        modelos[k] = XGBClassifier(objective='binary:logistic', tree_method='hist', random_state=42, n_jobs=-1, **AJUSTES).fit(x[a], y, sample_weight=peso)
    return modelos


def preguntar(modelos, clips, x):
    """La balanza de cada clip. A cada paciente le contesta el que no lo vio."""
    p = np.full(len(clips), np.nan)
    for k, m in modelos.items():
        s = (clips.pliegue == k).to_numpy()
        p[s] = m.predict_proba(x[s])[:, 1]
    assert np.isfinite(p).all()
    return en_balanza(p)


def en_balanza(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def lado_del_sistema(notas):
    return en_balanza((notas.prob_GN / (notas.prob_GN + notas.prob_CF)).to_numpy(float))


def con_sesion(lado, notas, clips):
    """clips: las filas de las notas, con file, session, posicion_s y clip_desde_edf_s. Cada posición del clip va por separado.
    Solo cuentan esta crisis y las anteriores (es lo que tendría la demo), y no cuentan las que el sistema llama ausencia."""
    t = pd.DataFrame({'lado': np.where(notas.prediccion.to_numpy() == 'AB', np.nan, lado), 'sesion': (clips.patient + '_' + clips.session.astype(str)).to_numpy(),
                      'file': clips.file.to_numpy(), 'posicion': clips.posicion_s.to_numpy(), 'cuando': (clips.clip_desde_edf_s + clips.posicion_s).to_numpy()})
    t = t.sort_values(['file', 'cuando'], kind='stable')
    media = t.groupby(['sesion', 'posicion']).lado.transform(lambda s: s.expanding().mean()).sort_index().to_numpy()
    return np.where(np.isnan(media), lado, media)


def juntar(notas, lado, nombre):
    """Las notas del sistema, eligiendo entre focal y generalizada con la balanza nueva. Las ausencias se quedan como estaban."""
    gn = 1 / (1 + np.exp(-lado))
    resto = 1 - notas.prob_AB.to_numpy(float)
    salida = notas.assign(modelo=nombre, prob_CF=resto * (1 - gn), prob_GN=resto * gn)
    salida['prediccion'] = np.where(notas.prediccion == 'AB', 'AB', np.where(lado > 0, 'GN', 'CF'))
    return salida.assign(acierto=salida.prediccion == salida.clase_tang)


def juzgar(nuevas, antes, gemelas):
    """(tabla, la elegida o None). nuevas: {candidata: {'inicio', 'desplazados': notas}}; antes: igual, del sistema definitivo;
    gemelas: {candidata: notas del inicio} de la misma candidata SIN las medidas del arranque (solo las que llevan especialista).
    Pasa si: a) la media de la F1 de focales y generalizadas sube al menos MEJORA_MINIMA; b) el intervalo queda por encima de 0;
    c) con los clips desplazados no empeora con claridad; d) si lleva el arranque, gana a su gemela."""
    def texto(d):
        return '{:+.3f} [{:+.3f}, {:+.3f}]'.format(*d).replace(',', ';').replace('.', ',').replace(';', ',')
    filas, sube = {}, {}
    for c in CANDIDATAS:
        d, p = (diferencia(nuevas[c][e], antes[e], NIVEL) for e in ('inicio', 'desplazados'))
        g = diferencia(nuevas[c]['inicio'], gemelas[c], NIVEL) if c in gemelas else None
        pasa = d[0] >= MEJORA_MINIMA and d[1] > 0 and p[2] >= 0 and (g is None or g[0] > 0)
        filas[c] = {'a y b) clip del inicio': texto(d), 'c) desplazados': texto(p), 'd) frente a su gemela': 'no hace falta' if g is None else texto(g), 'pasa': bool(pasa)}
        if pasa:
            sube[c] = d[0]
    elegida = next((c for c in CANDIDATAS if c in sube and sube[c] >= max(sube.values()) - EMPATE), None)
    return pd.DataFrame(filas).T.rename_axis('candidata'), elegida
