"""Comparar TODAS las formas de juntar los modelos de clasificación ya entrenados y quedarse con la mejor (F05.16.TUSZ).

Motivo para cambiar: que cambie qué piezas se juntan, cómo se juntan o cuándo se adopta la ganadora.

Una combinación = la media de lo que dicen unas piezas (todos los grupos posibles de 1 a 6) y un "freno" a las ausencias: la
probabilidad de AB se multiplica por 1, 0,7 o 0,5 antes de elegir el tipo. No se entrena nada. 63 grupos × 3 frenos = 189.

Regla (fijada el 2026-12-20, ANTES de pasar ninguna combinación por las alarmas del detector, pero DESPUÉS de ver los otros
exámenes):
    1. La candidata es la de mejor nota (F1 macro media de inicio y desplazados, con todas las crisis de la validación cruzada).
    2. Se adopta si, en 🟡 dev y con los clips que llegarían a la demo:
        a) desde la alarma del detector, la F1 macro no baja más de EMPATE
        b) con el clip del continuo (todas las crisis de dev), tampoco
        c) en al menos uno de los dos sube
        d) en ninguno de los dos pierde más de MAX_AUSENCIAS ausencias
No pide que la mejora sea "segura" (que su intervalo quede por encima de 0): se enseña el intervalo y se dice.
"""

import itertools

import numpy as np
import pandas as pd

from tfm_comun.entorno.rutas import carpeta_corpus

# clave -> (nombre en las notas guardadas, notebook, en sencillo)
PIEZAS = {
    'xgb_actual': ('x3_xgboost_realista', 'F05.08', 'XGBoost de ahora'),
    'red_actual': ('r3_red_realista', 'F05.08', 'red de ahora'),
    'xgb_debiles': ('xgboost_debiles', 'F05.15', 'XGBoost con crisis débiles'),
    'red_debiles': ('red_debiles', 'F05.15', 'red con crisis débiles'),
    'red_gemela': ('red_gemela', 'F05.14', 'red de ahora, entrenada otra vez'),
    'red_canales': ('red_canales', 'F05.14', 'red que aprendió los canales'),
}
ACTUAL = (('xgb_actual', 'red_actual'), 1.0)         # mezcla_3_realista
FRENOS = (1.0, 0.7, 0.5)
EXAMENES = ('inicio', 'desplazados')
CLASES = ('CF', 'GN', 'AB')
PROB = [f'prob_{c}' for c in CLASES]
EMPATE, MAX_AUSENCIAS = 0.01, 1


def leer_piezas(corpus='tusz'):
    """{(pieza, examen): notas}, con las mismas crisis y en el mismo orden. Las débiles tienen además 'debilitadas'."""
    raiz = carpeta_corpus(5, corpus)
    n14 = pd.read_csv(raiz / '14_red_canales' / f'notas_{corpus}.csv', low_memory=False).rename(columns={'clip': 'examen'})
    n15 = pd.read_csv(raiz / '15_crisis_debiles' / f'notas_{corpus}.csv', low_memory=False)
    todas, salida = pd.concat([n14, n15], ignore_index=True), {}
    de = {nombre: clave for clave, (nombre, _, _) in PIEZAS.items()}
    for (modelo, examen), n in todas[todas.modelo.isin(de)].groupby(['modelo', 'examen']):
        salida[(de[modelo], examen)] = n.sort_values('crisis_id').reset_index(drop=True)
    for examen in EXAMENES:
        ids = [salida[(p, examen)].crisis_id for p in PIEZAS]
        assert all(i.equals(ids[0]) for i in ids), f'Las piezas no tienen las mismas crisis en {examen}.'
    return salida


def todas_las_combinaciones():
    return [(grupo, freno) for n in range(1, len(PIEZAS) + 1) for grupo in itertools.combinations(PIEZAS, n) for freno in FRENOS]


def nombre(combinacion):
    grupo, freno = combinacion
    return ' + '.join(grupo) + ('' if freno == 1 else f' · freno {freno}'.replace('.', ','))


def juntar(notas, combinacion, examen):
    """Las notas de una combinación en un examen. notas: {(pieza, examen): notas}."""
    grupo, freno = combinacion
    base = notas[(grupo[0], examen)]
    p = np.mean([notas[(g, examen)][PROB].to_numpy(float) for g in grupo], axis=0) * [1, 1, freno]
    salida = base.assign(modelo=nombre(combinacion), prediccion=np.array(CLASES)[p.argmax(axis=1)])
    salida[PROB] = p / p.sum(axis=1, keepdims=True)
    return salida.assign(acierto=salida.prediccion == salida.clase_tang)


def _f1(real, dicho):
    cuenta = np.zeros((3, 3))
    np.add.at(cuenta, (real, dicho), 1)
    total = cuenta.sum(0) + cuenta.sum(1)
    return np.divide(2 * np.diag(cuenta), total, out=np.full(3, np.nan), where=total > 0)


class Comparador:
    """Puntúa muchas combinaciones deprisa. notas: las de leer_piezas()."""

    def __init__(self, notas):
        base = {e: notas[('xgb_actual', e)] for e in EXAMENES}
        self.real = {e: b.clase_tang.map({c: i for i, c in enumerate(CLASES)}).to_numpy() for e, b in base.items()}
        self.pliegue = {e: b.pliegue.to_numpy() for e, b in base.items()}
        self.dicho = {c: {e: (np.mean([notas[(g, e)][PROB].to_numpy(float) for g in c[0]], axis=0) * [1, 1, c[1]]).argmax(1) for e in EXAMENES}
                      for c in todas_las_combinaciones()}

    def f1(self, combinacion, examen, quienes=None):
        s = slice(None) if quienes is None else quienes[examen]
        return _f1(self.real[examen][s], self.dicho[combinacion][examen][s])

    def nota(self, combinacion, quienes=None):
        """La nota que ordena: la media de la F1 macro de los dos exámenes."""
        return float(np.mean([np.nanmean(self.f1(combinacion, e, quienes)) for e in EXAMENES]))

    def tabla(self):
        """Una fila por combinación, de mejor a peor."""
        filas = []
        for c in self.dicho:
            f = {e: self.f1(c, e) for e in EXAMENES}
            real, dicho = self.real['inicio'] == 2, self.dicho[c]['inicio'] == 2
            filas.append({'combinacion': c, 'piezas': ' + '.join(c[0]), 'freno': c[1], 'nota': self.nota(c), **{f'F1 macro {e}': np.nanmean(f[e]) for e in EXAMENES},
                          'media F1 CF-GN inicio': f['inicio'][:2].mean(), 'ausencias acertadas': int((real & dicho).sum()), 'ausencias falsas': int((~real & dicho).sum())})
        return pd.DataFrame(filas).sort_values(['nota', 'piezas'], ascending=[False, True], kind='stable').reset_index(drop=True)

    def por_turnos(self, notas):
        """Elegir con 4 pliegues y examinar en el quinto: ({examen: notas}, {pliegue: combinación elegida})."""
        elegidas, partes = {}, {e: [] for e in EXAMENES}
        for k in sorted(set(self.pliegue['inicio'])):
            otros = {e: self.pliegue[e] != k for e in EXAMENES}
            elegidas[int(k)] = max(self.dicho, key=lambda c: self.nota(c, otros))
            for e in EXAMENES:
                n = juntar(notas, elegidas[int(k)], e)
                partes[e].append(n[n.pliegue == k])
        return {e: pd.concat(p).sort_values('crisis_id').reset_index(drop=True) for e, p in partes.items()}, elegidas


def juzgar(diferencias, ausencias_perdidas):
    """(tabla de condiciones, se_adopta). diferencias: {'alarma': (d, desde, hasta), 'continuo': ...}; ausencias_perdidas: igual."""
    def texto(v):
        return f'{v:+.3f}'.replace('.', ',')

    def rango(d):
        return f'{texto(d[0])} [{texto(d[1])}, {texto(d[2])}]'
    a, c = diferencias['alarma'], diferencias['continuo']
    peor = max(ausencias_perdidas.values())
    filas = [(f'a) desde la alarma, no baja más de {texto(EMPATE)[1:]}', rango(a), a[0] >= -EMPATE),
             (f'b) con el clip del continuo, tampoco', rango(c), c[0] >= -EMPATE),
             ('c) sube en al menos uno de los dos', f'{texto(a[0])} y {texto(c[0])}', max(a[0], c[0]) > 0),
             (f'd) no pierde más de {MAX_AUSENCIAS} ausencia en ninguno', ' · '.join(f'{e}: {-v:+d}' for e, v in ausencias_perdidas.items()), peor <= MAX_AUSENCIAS)]
    tabla = pd.DataFrame(filas, columns=['condición', 'resultado', 'cumple']).set_index('condición')
    tabla['cumple'] = tabla.cumple.astype(bool)
    return tabla, bool(tabla.cumple.all())
