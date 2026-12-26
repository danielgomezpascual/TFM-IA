"""El tipo de crisis al cerrar la sesión, y cuándo responder "no lo sé" (F05.27.TUSZ).

Motivo para cambiar: que cambie cómo se juntan las crisis de una sesión, cuándo se acepta o cuándo se responde "no lo sé".

En sencillo: el sistema da un tipo PROVISIONAL a cada crisis. Al acabar la sesión, la balanza de cada crisis se cambia por la
media de las balanzas de TODAS las crisis de esa sesión, también las posteriores: ese es el tipo DEFINITIVO. No se entrena
nada y no se usa ninguna etiqueta. Las ausencias no se tocan ni cuentan en la media.
(La balanza está en focal_o_generalizada.py: positivo = generalizada, negativo = focal, cerca de 0 = duda.)

    con_toda_la_sesion()       la balanza media de la sesión
    con_sesiones_barajadas()   el control: las mismas crisis de cada paciente, repartidas al azar entre sus sesiones
    techo()                    la nota de quien acertara siempre el tipo principal de cada sesión (o de cada paciente)
    auc_por_paciente()         la cifra que decide: la AUC CF-GN con cada paciente pesando lo mismo
    juzgar()                   la regla, propuesta en la revisión de tres agentes y aprobada por Dani el 2026-12-23
    parte_del_azar()           cuántos repartos al azar igualan lo conseguido (se informa; no decide)
    contesta()                 qué crisis se contestan y cuáles se quedan en "no lo sé"

⚠️ La regla se fijó DESPUÉS de haber visto la mejora de la sesión con estas mismas crisis: hay que declararlo.
"""

import numpy as np
import pandas as pd

from tfm_comun.clasificacion.focal_generalizada import DOS_TIPOS, UN_TIPO, media_f1, tipo_de_paciente
from tfm_comun.clasificacion.focal_o_generalizada import juntar
from tfm_comun.clasificacion.juzgar_mejora import ausencias_acertadas, diferencia
from tfm_comun.clasificacion.regla_mejora import CLASES_QUE_DECIDEN, MAX_AUSENCIAS_PERDIDAS

NIVEL = 0.95                    # una sola candidata
MAX_BAJADA_F1 = 0.005           # freno: la media F1 CF-GN no puede bajar más que esto en ningún examen
BARAJADAS = 1000                # repartos al azar del control
PARTE_DUDOSA = 0.20             # "no lo sé": el 20 % de las focales y generalizadas con la balanza más cerca de 0
VECES, SEMILLA = 10_000, 42     # sorteos de pacientes


# ── La sesión ────────────────────────────────────────────────────────────────────────────────────────────────────────
def nombre_sesion(clips):
    return (clips.patient + '_' + clips.session.astype(str)).to_numpy()


def con_toda_la_sesion(lado, notas, clips, sesion=None):
    """La balanza media de todas las crisis de la sesión. Cada posición del clip (0, 3, 6 y 9 s) va por separado.

    Parámetros:
        lado: la balanza de cada fila. notas, clips: en el mismo orden (clips, con patient, session y posicion_s).
        sesion: a qué sesión va cada fila; si no se da, la suya.
    """
    sesion = nombre_sesion(clips) if sesion is None else sesion
    ausencia = (notas.prediccion == 'AB').to_numpy()
    grupo = pd.factorize(pd.Series(sesion).astype(str) + '|' + clips.posicion_s.astype(str).to_numpy())[0]
    suma = np.bincount(grupo, np.where(ausencia, 0, lado))
    cuantas = np.bincount(grupo, ~ausencia)
    media = np.divide(suma, cuantas, out=np.zeros_like(suma), where=cuantas > 0)[grupo]
    return np.where(ausencia, lado, media)


def con_sesiones_barajadas(lado, notas, clips, veces=BARAJADAS, semilla=SEMILLA):
    """El control. En cada vuelta, las crisis de cada paciente se reparten al azar entre sus sesiones (del mismo tamaño).

    Si lo que ayuda es solo promediar crisis del mismo paciente, aquí saldría igual de bien. Solo con el clip del inicio.
    Devuelve una tabla con las cifras() de cada vuelta.
    """
    rng, sesion = np.random.default_rng(semilla), nombre_sesion(clips)
    pacientes = list(clips.reset_index(drop=True).groupby('patient').indices.values())
    filas = []
    for _ in range(veces):
        al_azar = sesion.copy()
        for i in pacientes:
            al_azar[i] = sesion[i][rng.permutation(len(i))]
        n = juntar(notas, con_toda_la_sesion(lado, notas, clips, al_azar), 'barajada')
        filas.append(cifras(n))
    return pd.DataFrame(filas)


def cifras(notas):
    """Las dos cifras de la ronda y el % de aciertos en focales y generalizadas, según el paciente."""
    sirve, tipo = notas.clase_tang.isin(CLASES_QUE_DECIDEN), tipo_de_paciente(notas)
    return {'media F1 CF-GN': media_f1(notas), 'AUC por paciente': auc_por_paciente(notas),
            **{f'% aciertos · {t}': 100 * notas.acierto[sirve & (tipo == t)].mean() for t in (UN_TIPO, DOS_TIPOS)}}


def parte_del_azar(definitivo, barajadas):
    """Por cifra: lo conseguido, la media de los repartos al azar y el % de repartos que lo iguala o supera."""
    real = cifras(definitivo)
    return pd.DataFrame({c: {'con sus sesiones': real[c], 'barajadas (media)': barajadas[c].mean(),
                             '% de repartos que lo igualan': 100 * (barajadas[c] >= real[c] - 1e-12).mean()} for c in barajadas.columns}).T


def techo(notas, grupo):
    """Media F1 CF-GN si cada focal o generalizada llevara el tipo más repetido de su grupo (sesión o paciente).

    Usa las etiquetas: no es un modelo, es hasta dónde se podría llegar dando un solo tipo a cada grupo.
    """
    n = notas.reset_index(drop=True)
    sirve = n.clase_tang.isin(CLASES_QUE_DECIDEN)
    generalizadas = (n.clase_tang == 'GN')[sirve].groupby(np.asarray(grupo)[sirve]).transform('mean')
    dice = n.clase_tang.copy()
    dice[sirve] = np.where(generalizadas > 0.5, 'GN', 'CF')
    return media_f1(n.assign(prediccion=dice))


# ── La cifra que decide ──────────────────────────────────────────────────────────────────────────────────────────────
def _preparar(notas):
    """Solo CF y GN: (peso de las GN, peso de las CF) por paciente y por valor de la balanza, de menor a mayor.
    Cada paciente pesa 1 en total, tenga 1 crisis o 100."""
    n = notas[notas.clase_tang.isin(CLASES_QUE_DECIDEN)]
    quien, pacientes = pd.factorize(n.patient, sort=True)
    valor = np.unique((n.prob_GN / (n.prob_GN + n.prob_CF)).round(12), return_inverse=True)[1]
    peso, es_gn = 1 / np.bincount(quien)[quien], (n.clase_tang == 'GN').to_numpy()
    gn, cf = (np.zeros((len(pacientes), valor.max() + 1)) for _ in range(2))
    np.add.at(gn, (quien[es_gn], valor[es_gn]), peso[es_gn])
    np.add.at(cf, (quien[~es_gn], valor[~es_gn]), peso[~es_gn])
    return gn, cf


def _auc(gn, cf):
    """AUC con pesos: cuántas veces la generalizada queda por encima de la focal (los empates cuentan media)."""
    por_debajo = np.cumsum(cf, axis=-1) - cf
    return (gn * (por_debajo + cf / 2)).sum(-1) / (gn.sum(-1) * cf.sum(-1))


def auc_por_paciente(notas):
    gn, cf = _preparar(notas)
    return float(_auc(gn.sum(0), cf.sum(0)))


def diferencia_auc(nuevo, partida, nivel=NIVEL, veces=VECES, semilla=SEMILLA):
    """(diferencia, desde, hasta) de la AUC por paciente: nuevo - partida, sorteando pacientes, los mismos para los dos."""
    assert np.array_equal(nuevo.crisis_id, partida.crisis_id), 'Los dos modelos deben tener las mismas crisis, en el mismo orden.'
    (ga, ca), (gb, cb) = _preparar(nuevo), _preparar(partida)
    rng, d = np.random.default_rng(semilla), []
    for hechas in range(0, veces, 500):                        # de 500 en 500, para no llenar la memoria
        w = rng.multinomial(len(ga), np.full(len(ga), 1 / len(ga)), size=min(500, veces - hechas)).astype(float)
        d.append(_auc(w @ ga, w @ ca) - _auc(w @ gb, w @ cb))
    cola = (1 - nivel) / 2
    desde, hasta = np.quantile(np.concatenate(d), [cola, 1 - cola])
    return auc_por_paciente(nuevo) - auc_por_paciente(partida), float(desde), float(hasta)


# ── La regla ─────────────────────────────────────────────────────────────────────────────────────────────────────────
def juzgar(nuevas, antes):
    """(tabla de condiciones, se_acepta). nuevas, antes: {'inicio', 'desplazados': notas}."""
    def texto(v, cifras=3):
        return f'{v:+.{cifras}f}'.replace('.', ',')
    d, desde, hasta = diferencia_auc(nuevas['inicio'], antes['inicio'])
    f = {e: diferencia(nuevas[e], antes[e], NIVEL) for e in ('inicio', 'desplazados')}
    perdidas = ausencias_acertadas(antes['inicio']) - ausencias_acertadas(nuevas['inicio'])
    filas = [('a) la AUC por paciente sube y no es suerte', f'{texto(d)} [{texto(desde)}, {texto(hasta)}]', desde > 0),
             *[(f'{letra}) la media F1 CF-GN no baja más de {texto(MAX_BAJADA_F1)[1:]} ({e})', '{} [{}, {}]'.format(*map(texto, f[e])), f[e][0] >= -MAX_BAJADA_F1)
               for letra, e in (('b', 'inicio'), ('c', 'desplazados'))],
             (f'd) no pierde más de {MAX_AUSENCIAS_PERDIDAS} ausencias', f'pierde {perdidas}', perdidas <= MAX_AUSENCIAS_PERDIDAS)]
    tabla = pd.DataFrame(filas, columns=['condición', 'resultado', 'cumple']).set_index('condición')
    tabla['cumple'] = tabla.cumple.astype(bool)
    return tabla, bool(tabla.cumple.all())


# ── "No lo sé" ───────────────────────────────────────────────────────────────────────────────────────────────────────
def contesta(notas, lado, parte=PARTE_DUDOSA):
    """Qué crisis se contestan. El corte de duda de cada pliegue se elige con los OTROS cuatro, sin mirar etiquetas.

    Las que el sistema llama ausencia se contestan siempre: de ellas decide el especialista.
    Devuelve (máscara, {pliegue: corte}).
    """
    ausencia, pliegue, seguridad = (notas.prediccion == 'AB').to_numpy(), notas.pliegue.to_numpy(), np.abs(lado)
    cortes = {int(k): float(np.quantile(seguridad[(pliegue != k) & ~ausencia], parte)) if parte else 0.0 for k in np.unique(pliegue)}
    return ausencia | (seguridad >= pd.Series(pliegue).map(cortes).to_numpy()), cortes
