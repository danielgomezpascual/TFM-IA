"""
De las notas clip a clip a ALARMAS, y cómo se mide una regla de alarma en el examen en continuo (F04.07.TUSZ).

Motivo para cambiar: que cambie la regla de alarma o cómo se cuentan crisis detectadas, falsas alarmas o el retraso.

La regla, en sencillo (como un detector de humo que no salta por una chispa):
    1. Un clip está "por encima" si su nota pasa del UMBRAL.
    2. Salta una alarma cuando hay `seguidos` clips seguidos por encima (seguidos = 2 -> 24 s de evidencia).
       La alarma empieza en el último de esos clips (cuando ya se sabe) y dura mientras sigan por encima.
       Con clips solapados (uno cada salto_s, F04.06.TUSZ con salto), "seguidos" son clips que empiezan cada salto_s:
       seguidos = 1 + evidencia_s / salto_s (parametros.seguidos_de).
    3. Dos alarmas separadas por menos de `fusion_s` segundos se juntan en una.
Cómo se cuenta (any-overlap, el estándar de TUSZ):
    - Crisis DETECTADA: alguna alarma la toca. RETRASO: desde que empieza la crisis hasta que salta la alarma.
    - FALSA ALARMA: una alarma que no toca ninguna crisis. Se da por cada 24 h de EEG.
"""

import numpy as np
import pandas as pd

from tfm_comun.deteccion.continuo.parametros import CLIP_S, GRUPOS_EQUILIBRIO, HORAS_DIA, MAX_FALSAS_24H


def ordenar(clips):
    """Los clips en orden de fichero y tiempo (lo que necesitan las alarmas)."""
    return clips.sort_values(['file', 'clip_desde_s']).reset_index(drop=True)


def segundos_por_fichero(clips):
    """Segundos de EEG que cubren los clips de cada fichero: del principio del primero al final del último.

    Con clips seguidos sin solape es la suma de sus segundos; con clips solapados (uno cada 2 s) NO: sumar los 12 s de
    cada clip contaría cada segundo 6 veces.
    """
    fin = clips.clip_desde_s + clips.segundos_validos
    return fin.groupby(clips.file).max() - clips.clip_desde_s.groupby(clips.file).min()


def horas_examinadas(clips):
    """Horas de EEG examinadas (sin contar dos veces lo que se solapa)."""
    return float(segundos_por_fichero(clips).sum() / 3600)


def alarmas(clips, nota, umbral, seguidos, fusion_s, clip_s=CLIP_S, salto_s=None):
    """Las alarmas de una regla: DataFrame (file, inicio_s, fin_s, aviso_s), una fila por alarma.

    Parámetros:
        clips: ordenar(clips) (file, clip_desde_s). nota: array en el mismo orden.
        salto_s: cada cuántos segundos empieza un clip (None = clip_s: clips seguidos sin solape, como antes).
    """
    salto_s = clip_s if salto_s is None else salto_s
    arriba = np.asarray(nota) >= umbral
    fichero = clips.file.to_numpy()
    desde = clips.clip_desde_s.to_numpy(dtype=float)
    # 1) Rachas: clips por encima, seguidos en el mismo fichero (sin huecos de tiempo)
    nuevo = np.ones(len(clips), bool)
    nuevo[1:] = ~(arriba[:-1] & (fichero[1:] == fichero[:-1]) & np.isclose(desde[1:] - desde[:-1], salto_s))
    racha = np.cumsum(nuevo)
    posicion = np.arange(len(clips)) - np.flatnonzero(nuevo)[racha - 1]            # 0, 1, 2... dentro de la racha
    # 2) Alarma: desde el clip número `seguidos` de cada racha hasta su final
    activa = arriba & (posicion >= seguidos - 1)
    if not activa.any():
        return pd.DataFrame(columns=['file', 'inicio_s', 'fin_s', 'aviso_s'])
    t = pd.DataFrame({'file': fichero[activa], 'racha': racha[activa], 'desde': desde[activa]})
    al = t.groupby('racha').agg(file=('file', 'first'), inicio_s=('desde', 'min'), fin_s=('desde', 'max'))
    al['fin_s'] += clip_s
    al['aviso_s'] = al.inicio_s + clip_s                                           # al acabar ese clip ya se sabe
    al = al.sort_values(['file', 'inicio_s']).reset_index(drop=True)
    # 3) Juntar las alarmas del mismo fichero separadas por menos de fusion_s
    if fusion_s > 0 and len(al) > 1:
        separada = np.ones(len(al), bool)
        separada[1:] = ~((al.file.to_numpy()[1:] == al.file.to_numpy()[:-1])
                         & (al.inicio_s.to_numpy()[1:] - al.fin_s.to_numpy()[:-1] < fusion_s))
        grupo = np.cumsum(separada)
        al = al.groupby(grupo).agg(file=('file', 'first'), inicio_s=('inicio_s', 'min'), fin_s=('fin_s', 'max'),
                                   aviso_s=('aviso_s', 'min')).reset_index(drop=True)
    return al[['file', 'inicio_s', 'fin_s', 'aviso_s']]


def medir(al, crisis, horas):
    """Las cifras de unas alarmas frente a las crisis anotadas.

    Parámetros:
        al: alarmas(). crisis: tabla de crisis (file, crisis_id, inicio_s, fin_s). horas: horas de EEG examinadas.
    Devuelve: (cifras, por_crisis, al_marcadas): un diccionario; una tabla con, por crisis, si se detectó y con qué
    retraso; y las alarmas con la columna 'falsa' (True = no toca ninguna crisis).
    """
    al = al.reset_index(drop=True)
    cruce = (crisis[['file', 'crisis_id', 'inicio_s', 'fin_s']]
             .merge(al.reset_index().rename(columns={'index': 'alarma'}), on='file', how='inner', suffixes=('', '_al')))
    cruce = cruce[(cruce.inicio_s_al < cruce.fin_s) & (cruce.fin_s_al > cruce.inicio_s)]
    retraso = (cruce.aviso_s - cruce.inicio_s).groupby(cruce.crisis_id).min()
    por_crisis = crisis[['crisis_id']].assign(detectada=crisis.crisis_id.isin(retraso.index),
                                              retraso_s=crisis.crisis_id.map(retraso))
    al = al.assign(falsa=~al.index.isin(cruce.alarma))
    n_falsas = int(al.falsa.sum())
    cifras = {
        'crisis': len(crisis), 'detectadas': int(por_crisis.detectada.sum()),
        'sensibilidad': float(por_crisis.detectada.mean()) if len(crisis) else np.nan,
        'alarmas': len(al), 'falsas': n_falsas,
        'falsas_24h': n_falsas / horas * HORAS_DIA if horas > 0 else np.nan,
        'retraso_mediano_s': float(por_crisis.retraso_s.median()) if por_crisis.detectada.any() else np.nan,
    }
    if 'grupo' in crisis.columns:          # la sensibilidad de cada grupo y su media (todos los grupos pesan lo mismo)
        detectada = por_crisis.detectada.to_numpy()
        partes = []
        for g in GRUPOS_EQUILIBRIO:
            de_g = (crisis.grupo == g).to_numpy()
            cifras[f'sensibilidad_{g}'] = float(detectada[de_g].mean()) if de_g.any() else np.nan
            if de_g.any():
                partes.append(cifras[f'sensibilidad_{g}'])
        cifras['sensibilidad_equilibrada'] = float(np.mean(partes)) if partes else np.nan
    return cifras, por_crisis, al


def por_paciente(clips, al_marcadas, crisis, por_crisis):
    """Una fila por paciente: horas de EEG, crisis, crisis detectadas y falsas alarmas (con la regla elegida)."""
    paciente_de = clips.drop_duplicates('file').set_index('file').patient
    segundos = segundos_por_fichero(clips)
    tabla = pd.DataFrame({'horas': segundos.groupby(segundos.index.map(paciente_de)).sum() / 3600})
    tabla.index.name = 'patient'
    c = crisis.merge(por_crisis, on='crisis_id')
    tabla['crisis'] = c.groupby('patient').size()
    tabla['detectadas'] = c.groupby('patient').detectada.sum()
    tabla['falsas'] = al_marcadas[al_marcadas.falsa].file.map(paciente_de).value_counts()
    tabla = tabla.fillna(0)
    tabla[['crisis', 'detectadas', 'falsas']] = tabla[['crisis', 'detectadas', 'falsas']].astype(int)
    tabla['falsas_24h'] = tabla.falsas / tabla.horas * HORAS_DIA
    return tabla


def intervalo(tabla_pacientes, veces=500, nivel=0.95, semilla=42):
    """Intervalo de confianza de la sensibilidad y de las falsas alarmas por 24 h, sorteando PACIENTES (como la AUC).

    Devuelve: {'sensibilidad': (inf, sup), 'falsas_24h': (inf, sup)}.
    """
    rng = np.random.default_rng(semilla)
    t = tabla_pacientes[['horas', 'crisis', 'detectadas', 'falsas']].to_numpy(float)
    sens, falsas = [], []
    for _ in range(veces):
        m = t[rng.integers(0, len(t), len(t))].sum(axis=0)
        sens.append(m[2] / m[1] if m[1] > 0 else np.nan)
        falsas.append(m[3] / m[0] * HORAS_DIA if m[0] > 0 else np.nan)
    a = (1 - nivel) / 2
    return {'sensibilidad': tuple(np.nanquantile(sens, [a, 1 - a])),
            'falsas_24h': tuple(np.nanquantile(falsas, [a, 1 - a]))}


def rejilla(clips, nota, crisis, horas, umbrales, seguidos, fusiones, clip_s=CLIP_S, salto_s=None):
    """Las cifras de todas las combinaciones de la rejilla: una fila por (umbral, seguidos, fusion_s)."""
    filas = []
    for u in umbrales:
        for s in seguidos:
            for f in fusiones:
                cifras, _, _ = medir(alarmas(clips, nota, u, s, f, clip_s, salto_s), crisis, horas)
                filas.append({'umbral': u, 'seguidos': s, 'fusion_s': f, **cifras})
    return pd.DataFrame(filas)


def elegir(tabla, max_falsas_24h=MAX_FALSAS_24H, criterio='sensibilidad'):
    """La regla elegida: con como mucho max_falsas_24h, la que más puntúa en `criterio`.

    criterio: 'sensibilidad' (todas las crisis juntas) o 'sensibilidad_equilibrada' (media de la sensibilidad de cada
    grupo: focales, generalizadas y ausencias pesan lo mismo; F04.07.TUSZ desde el 2026-12-15).
    Empate -> más crisis en total -> menos falsas alarmas -> menos retraso -> la más sencilla (menos seguidos, menos fusión).
    Devuelve la fila elegida (Serie) o None si ninguna cumple.
    """
    validas = tabla[tabla.falsas_24h <= max_falsas_24h]
    if validas.empty:
        return None
    columnas = list(dict.fromkeys([criterio, 'sensibilidad', 'falsas_24h', 'retraso_mediano_s', 'seguidos', 'fusion_s']))
    orden = validas.sort_values(columnas, ascending=[False if c in (criterio, 'sensibilidad') else True for c in columnas])
    return orden.iloc[0]


def frontera(tabla, criterio='sensibilidad'):
    """Los puntos de la rejilla que no tienen ninguno mejor en las dos cosas a la vez (más `criterio` y menos falsas
    alarmas): la "curva" de lo mejor que se puede conseguir, ordenada de menos a más falsas alarmas."""
    t = tabla.sort_values(['falsas_24h', criterio], ascending=[True, False])
    mejor, filas = -1.0, []
    for i, fila in t.iterrows():
        if fila[criterio] > mejor + 1e-12:
            filas.append(i)
            mejor = fila[criterio]
    return t.loc[filas].reset_index(drop=True)


class ReferenciaRangos:
    """Convierte las notas de un modelo en su RANGO (0-1) según una distribución de referencia fija (la de 🟡 dev), y al
    revés.

    Para mezclar dos modelos a partes iguales (como deteccion/comparacion.mezcla_rangos) hace falta que la escala sea
    la misma. En el examen normal, el rango se calculaba dentro del propio examen; en continuo, para poder usar luego
    la MISMA regla en 🟢 eval, el rango se mide siempre contra las notas de 🟡 dev (se guardan con la regla).
    """

    def __init__(self, notas_referencia, n_puntos=10001):
        self.cuantiles = np.quantile(np.asarray(notas_referencia, dtype=float), np.linspace(0, 1, n_puntos))

    @classmethod
    def desde_cuantiles(cls, cuantiles):
        """La misma referencia, a partir de los cuantiles ya guardados (cuantiles_mezcla_tusz.npz de F04.07.TUSZ)."""
        ref = cls.__new__(cls)
        ref.cuantiles = np.asarray(cuantiles, dtype=float)
        return ref

    def rango(self, nota):
        """De nota a rango (0-1): qué parte de las notas de referencia queda por debajo."""
        return np.interp(np.asarray(nota, dtype=float), self.cuantiles, np.linspace(0, 1, len(self.cuantiles)))

    def nota(self, rango):
        """De rango (0-1) a la nota de este modelo que ocupa ese lugar (lo contrario de rango())."""
        return np.interp(np.asarray(rango, dtype=float), np.linspace(0, 1, len(self.cuantiles)), self.cuantiles)


def rango_propio(nota):
    """El rango (0-1) de cada nota entre TODAS las notas del mismo modelo en el mismo examen: qué parte de los clips
    tiene una nota igual o más baja. Para el umbral relativo (F04.07.TUSZ, 2026-12-15): no usa etiquetas, solo cómo
    reparte las notas el modelo, y así la misma regla sirve para modelos con escalas distintas (🟡 dev, pliegues, eval).
    """
    nota = np.asarray(nota, dtype=float)
    ordenadas = np.sort(nota)
    return (np.searchsorted(ordenadas, nota, side='right') / len(nota)).astype(np.float64)


def mezcla(nota_a, nota_b, ref_a, ref_b):
    """Mezcla a partes iguales de dos modelos: la media de sus rangos frente a su referencia de 🟡 dev, expresada en la
    escala de notas del PRIMER modelo.

    La media de rangos ordena los clips igual que la mezcla del examen normal (misma AUC). Pasarla a la escala de notas
    del primer modelo no cambia ese orden; solo hace que la misma rejilla de umbrales (0,30-0,95) tenga sentido: en
    rangos, casi todos los clips de crisis quedarían por encima de 0,95 y la rejilla no podría afinar.
    """
    return ref_a.nota((ref_a.rango(nota_a) + ref_b.rango(nota_b)) / 2).astype(np.float32)


# ---------------------------------------------------------------------------------------------------------------------
# Ausencias avisadas por paciente y regla para decidir un candidato (F04.07.TUSZ, 2026-12-15)
# ---------------------------------------------------------------------------------------------------------------------

def tipo_por_paciente(crisis, por_crisis, tipo):
    """Una fila por paciente con crisis de `tipo`: cuántas tiene, cuántas avisa la alarma y qué parte.

    Parámetros:
        crisis: tabla de crisis (crisis_id, patient, tipo). por_crisis: de medir() (crisis_id, detectada).
    """
    c = crisis[crisis.tipo == tipo].merge(por_crisis[['crisis_id', 'detectada']], on='crisis_id', how='left')
    c['detectada'] = c.detectada.fillna(False).astype(bool)
    t = c.groupby('patient').agg(crisis=('crisis_id', 'size'), avisadas=('detectada', 'sum'))
    t['parte'] = t.avisadas / t.crisis
    return t


def comparar_tipo(base, candidato, igual_o_mejor=(8, 12)):
    """Compara dos modelos paciente a paciente en un tipo (tablas de tipo_por_paciente(), mismos pacientes).

    Devuelve: (tabla, resumen). tabla: una fila por paciente con la parte avisada por cada uno y si mejora, empata o
    empeora. resumen: {'pacientes', 'mejoran', 'iguales', 'empeoran', 'igual_o_mejor', 'hacen_falta', 'cumple'}.
    Cumple si al menos `hacen_falta` pacientes quedan igual o mejor (8 de 12; con otro número, la misma proporción
    redondeada arriba) y hay más pacientes que mejoran que pacientes que empeoran.
    """
    t = base[['crisis', 'parte']].rename(columns={'parte': 'base'}).join(candidato[['parte']].rename(columns={'parte': 'candidato'}),
                                                                       how='outer').fillna(0.0)
    diferencia = t.candidato - t.base
    t['cambio'] = np.where(diferencia > 1e-9, 'mejora', np.where(diferencia < -1e-9, 'empeora', 'igual'))
    n = len(t)
    hacen_falta = int(np.ceil(igual_o_mejor[0] / igual_o_mejor[1] * n - 1e-9)) if n else 0
    mejoran, empeoran = int((t.cambio == 'mejora').sum()), int((t.cambio == 'empeora').sum())
    resumen = {'pacientes': n, 'mejoran': mejoran, 'iguales': n - mejoran - empeoran, 'empeoran': empeoran,
               'igual_o_mejor': n - empeoran, 'hacen_falta': hacen_falta,
               'cumple': bool(n > 0 and n - empeoran >= hacen_falta and mejoran > empeoran)}
    return t, resumen
