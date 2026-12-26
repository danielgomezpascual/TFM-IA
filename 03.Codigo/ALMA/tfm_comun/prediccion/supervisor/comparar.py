"""
El supervisor frente a lo más sencillo: subir el listón de la GRU.

Motivo para cambiar: que cambie cómo se elige un listón, cómo se compara o cuándo se acepta.

Callar avisos al azar también quita falsas alarmas. Lo que hay que demostrar es que el supervisor calla los que toca MEJOR que un listón más alto,
con las mismas falsas alarmas. Los dos listones de cada niño se eligen con los demás niños.
"""

import pandas as pd
from scipy.stats import binomtest

from tfm_comun.prediccion.alarmas import alarmas, resumen_rondas, suavizar_causal
from tfm_comun.prediccion.cierre_justo.listones import cifras, por_nino
from tfm_comun.prediccion.supervisor import parametros as P
from tfm_comun.prediccion.supervisor.aprender import persona


def supervisar(notas, puntos, liston):
    """Las notas con los avisos callados a 0. puntos: Serie con el índice de los avisos. liston: un número, o una Serie por niño."""
    corte = notas.patient.map(liston) if isinstance(liston, pd.Series) else liston
    p = puntos.reindex(notas.index)
    return notas.assign(nota=notas.nota.where(~(p.notna() & (p < corte)), 0.0))


class Contador:
    """Cuenta falsas alarmas muy deprisa, con la misma regla que alarmas.py. Solo sirve para elegir listones."""

    def __init__(self, notas):
        n = notas.assign(fin_s=notas.t_s + notas.segundos)
        self.rondas = []
        for (nino, _), g in n.groupby(['patient', 'ronda']):
            g = g.sort_values('fin_s')
            self.rondas.append((nino, g.index, g.fin_s.to_numpy(float), (g.clase != 'preictal').to_numpy()))
        self.horas = n.segundos.where(n.clase != 'preictal', 0).groupby(n.patient).sum() / 3600

    def falsas(self, nota, umbral):
        """Falsas alarmas de cada niño. nota: Serie con el índice de las notas."""
        total = dict.fromkeys(self.horas.index, 0)
        for nino, indice, fin, calma in self.rondas:
            total[nino] += int(alarmas(fin, suavizar_causal(fin, nota.loc[indice].to_numpy(float)), umbral)[calma].sum())
        return pd.Series(total)


def _primero_que_vale(falsas_de, listones, horas, objetivo):
    """El listón más bajo con el que esos niños no pasan de `objetivo` falsas alarmas por hora. Si ninguno llega, el último."""
    for liston in listones:
        if falsas_de(liston).reindex(horas.index).sum() / horas.sum() <= objetivo:
            return liston
    return listones[-1]


def barrer(contador, notas, para_elegir, progreso=None):
    """Las falsas alarmas de cada niño con cada listón. Es lo lento; con esto se elige para cualquier objetivo.

    Devuelve (de la GRU: tabla listón × niño, del supervisor: {persona k: tabla listón × niño, sin que k participe}).
    """
    gru = pd.DataFrame({u: contador.falsas(notas.nota, u) for u in P.LISTONES_GRU}).T
    quien = para_elegir if progreso is None else progreso(para_elegir, desc='listones', leave=False)
    supervisor = {k: pd.DataFrame({s: contador.falsas(supervisar(notas, para_elegir[k], s).nota, P.LISTON_GRU) for s in P.LISTONES_SUPERVISOR}).T for k in quien}
    return gru, supervisor


def elegir(contador, barridos, objetivo):
    """El listón de cada niño para la GRU y para el supervisor, elegidos con las demás personas. Devuelve dos Series por niño."""
    gru, supervisor = barridos
    ninos = contador.horas.index
    quien = persona(pd.Series(ninos, index=ninos))
    l_gru, l_sup = {}, {}
    for nino in ninos:
        otros = contador.horas[quien != quien[nino]]
        l_gru[nino] = _primero_que_vale(gru.loc.__getitem__, P.LISTONES_GRU, otros, objetivo)
        l_sup[nino] = _primero_que_vale(supervisor[quien[nino]].loc.__getitem__, P.LISTONES_SUPERVISOR, otros, objetivo)
    return pd.Series(l_gru, name='listón de la GRU'), pd.Series(l_sup, name='listón del supervisor')


def con_liston_alto(notas, liston):
    """Las notas en las que solo queda lo que llega al listón de cada niño: así todas las alarmas se cuentan con el oficial."""
    return notas.assign(nota=notas.nota.where(notas.nota >= notas.patient.map(liston), 0.0))


def resumen(notas):
    """(cifras de todos juntos, tabla por niño, crisis avisadas: Serie de bool por (patient, ronda)), con el listón oficial."""
    tabla = por_nino(notas, P.LISTON_GRU)
    ronda, _ = resumen_rondas(notas, umbral=P.LISTON_GRU)
    return cifras(tabla), tabla, ronda.set_index(['patient', 'ronda']).avisada.astype(bool)


def crisis_a_crisis(una, otra):
    """Las crisis que avisa solo una de las dos, y si la diferencia puede ser casualidad (McNemar exacto)."""
    otra = otra.reindex(una.index)
    solo_una, solo_otra = int((una & ~otra).sum()), int((~una & otra).sum())
    n = solo_una + solo_otra
    return {'solo la primera': solo_una, 'solo la segunda': solo_otra, 'p': float(binomtest(solo_una, n).pvalue) if n else 1.0}


def veredicto(oficial, liston, supervisor, pareja):
    """Cada condición y el veredicto. oficial, liston, supervisor: las cifras de cada uno. pareja: crisis_a_crisis(supervisor, listón)."""
    quita = 1 - supervisor['FA/h'] / oficial['FA/h']
    pierde = (oficial['avisadas'] - supervisor['avisadas']) / oficial['crisis']
    c = {
        'quita falsas alarmas': (quita >= P.BAJADA_FA, quita),
        'casi no pierde crisis': (pierde <= P.PERDIDA_CRISIS + 1e-9, pierde),
        'avisa más que el azar': (supervisor['p conjunta'] < P.ALFA, supervisor['p conjunta']),
        'avisa de más crisis que subir el listón': (supervisor['avisadas'] > liston['avisadas'] and supervisor['FA/h'] <= liston['FA/h'] + P.MARGEN_FA,
                                                    supervisor['avisadas'] - liston['avisadas']),
        'y no es casualidad': (pareja['p'] < P.ALFA, pareja['p']),
    }
    tabla = pd.DataFrame({k: {'se cumple': bool(ok), 'valor': float(v)} for k, (ok, v) in c.items()}).T
    si = tabla['se cumple'].astype(bool)
    imprescindibles = si[['quita falsas alarmas', 'avisa más que el azar', 'avisa de más crisis que subir el listón']].all()
    return tabla, '✅ se añade a la GRU' if si.all() else '🟡 promete, sin demostrar' if imprescindibles else '❌ no gana a subir el listón'
