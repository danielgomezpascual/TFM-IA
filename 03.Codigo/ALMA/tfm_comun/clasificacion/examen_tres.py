"""El examen de los tres juntos con pacientes nuevos (F05.38.TUSZ): sistema definitivo, votación del minuto y mapa de la extensión.

Motivo para cambiar: que cambie cómo contestan los modelos del mapa a un paciente que no estaba al aprender.

    entrenar()   los modelos del mapa de F05.37, guardándolos: por cada pliegue, un lector de canales y tres XGBoost que deciden
    contestar()  un paciente nuevo: cada pliegue lee la crisis con SU lector y decide; se hace la media de los cinco
"""

import numpy as np

from tfm_comun.clasificacion import focal_o_generalizada as FG
from tfm_comun.clasificacion import mapa_extension as MX
from tfm_comun.clasificacion import tres_opiniones as TO
from tfm_comun.clasificacion import trozos_crisis as TC
from tfm_comun.clasificacion.regla_mejora import CLASES_QUE_DECIDEN

DEFINITIVO, NUEVO, SIN_VOTACION, SIN_MAPA = 'sistema definitivo', 'los tres juntos', 'sistema y mapa', 'sistema y votación'
SISTEMAS = (DEFINITIVO, NUEVO, SIN_VOTACION, SIN_MAPA)          # las dos últimas solo informan


def _entradas(mapa, tabla, forma):
    return np.hstack([MX.medidas_del_mapa(mapa, tabla), forma])


def entrenar(rasgos, marcas, tabla, crisis, forma, avisar=None):
    """({pliegue: (lector, [XGBoost])}, balanza de cada crisis de 🔵🟡, contestada por quien no vio a su paciente)."""
    es, cfgn, pliegue = (crisis.clase_tang == 'GN').to_numpy(), crisis.clase_tang.isin(CLASES_QUE_DECIDEN).to_numpy(), crisis.pliegue.to_numpy()
    lectores = TO.lectores_dos_tipos(rasgos, marcas, tabla, crisis, avisar=avisar)
    p, modelos = np.zeros(len(crisis)), {}
    for k, mapa in MX.mapas(lectores, rasgos, tabla, crisis).items():
        a, e, x = cfgn & (pliegue != k), pliegue == k, _entradas(mapa, tabla, forma)
        w = TC._pesos(es[a], np.ones(a.sum()))
        modelos[k] = (lectores[frozenset({k})], [TC._modelo(s).fit(x[a], es[a], sample_weight=w) for s in TC.SEMILLAS])
        p[e] = np.mean([m.predict_proba(x[e])[:, 1] for m in modelos[k][1]], axis=0)
    return modelos, FG.en_balanza(p)


def contestar(modelos, rasgos, tabla, forma):
    """La balanza de cada crisis nueva: la media de todos los pliegues. No recibe ninguna etiqueta ni ninguna marca."""
    p = []
    for lector, deciden in modelos.values():
        x = _entradas(MX._leer(lector, rasgos), tabla, forma)
        p += [m.predict_proba(x)[:, 1] for m in deciden]
    return FG.en_balanza(np.mean(p, axis=0))


def los_sistemas(notas, votacion, mapa):
    """{sistema: notas}. notas: las del sistema definitivo; votacion y mapa: balanzas."""
    s = FG.lado_del_sistema(notas)
    lados = {NUEVO: (s + votacion + mapa) / 3, SIN_VOTACION: (s + mapa) / 2, SIN_MAPA: (s + votacion) / 2}
    return {DEFINITIVO: notas, **{q: FG.juntar(notas, lado, q) for q, lado in lados.items()}}
