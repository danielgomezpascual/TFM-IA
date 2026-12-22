"""
Elegir la forma de alarmar de cada ronda SOLO con su estudio, y medir el resultado de cada forma en el examen.

Motivo para cambiar: que cambie cómo se elige la forma (la métrica, las minirrondas) o cómo se junta el resultado.

Imágenes: fase_03_prediccion/chbmit/img/minirrondas_eleccion.png y ganancia_sobre_azar.png

En sencillo (validación anidada):
    1. Minirrondas (linea_base/minirrondas.py): dentro del ESTUDIO de una ronda se deja fuera una crisis cada vez
       (su ⏳ y sus piezas de 💤), se entrena con el resto y se pone nota a lo que se dejó fuera.
    2. Con esas notas se mide cada forma (formas_alarma.py) con la GANANCIA SOBRE EL AZAR:
           ganancia = crisis avisadas (parte) − probabilidad de avisar por casualidad en 30 min de calma
       (Snyder et al., 2008: sensibilidad por encima del azar). Junta en un número avisar mucho y pitar poco.
    3. La forma con más ganancia es la que se aplica al EXAMEN de esa ronda. El examen no se mira nunca al elegir.
       Con menos de MIN_CRISIS_ELEGIR crisis en el estudio, las minirrondas dicen muy poco: se usa FORMA_POR_DEFECTO.

Lo que suena por casualidad en el estudio: su 💤 son piezas sueltas de 5 min (emparejadas por hora, F02.03.CHB), no
bloques seguidos. Se mide en qué parte de las piezas suena la alarma (en frío) y se pasa a 30 min como si cada pieza
fuera independiente: p30 = 1 − (1 − p5)^6. Es una aproximación: solo sirve para ELEGIR, no para la nota final.
"""

import numpy as np
import pandas as pd

from tfm_comun.prediccion.alarmas import alarmas, resumen_rondas, resumen_ninos, suavizar_causal
from tfm_comun.prediccion.azar_prediccion import ventanas_calma, comparar_con_azar, veredicto_final, ALFA
from tfm_comun.prediccion.formas_alarma import FORMAS, umbral_propio
from tfm_comun.prediccion.umbrales_chbmit import SOP_S, UMBRAL_ALARMA

MIN_CRISIS_ELEGIR = 3                  # con menos crisis en el estudio, no se elige: forma por defecto
FORMA_POR_DEFECTO = 'B'                # la suavizada: la más sencilla que quita minutos sueltos
ORDEN_DESEMPATE = ['B', 'A', 'C', 'D']  # si dos formas empatan en ganancia, gana la primera de esta lista
PIEZA_CALMA_S = 5 * 60                 # piezas de 💤 del estudio (F02.03.CHB)


def _suaves(d, suavizado_s):
    """Notas suavizadas (solo pasado) de unos clips seguidos, en orden de tiempo: (fin_s, nota_suave)."""
    d = d.assign(fin_s=d.t_s + d.segundos).sort_values('fin_s')
    return d.fin_s.to_numpy(), suavizar_causal(d.fin_s.to_numpy(), d.nota.to_numpy(), suavizado_s)


def _notas_calma_suaves(calma, suavizado_s):
    """Todas las notas suavizadas de unas piezas de calma (cada pieza por separado)."""
    partes = [_suaves(p, suavizado_s)[1] for _, p in calma.groupby('pieza')]
    return np.concatenate(partes) if partes else np.array([])


def medir_forma(internas, forma, clase_positiva='preictal'):
    """Cómo funciona una forma en las minirrondas de UNA ronda: avisadas, p30 de calma y ganancia.

    Para C y D, el umbral de cada minirronda sale de la calma de las OTRAS minirrondas (así tampoco aquí se mira lo
    que se va a medir). Devuelve un dict con sensibilidad, p_azar (30 min), ganancia y el umbral para el examen
    (con toda la calma del estudio).
    """
    f = FORMAS[forma]
    avisadas, piezas, suenan = 0, 0, 0
    pliegues = sorted(internas.pliegue_interno.unique())
    for k in pliegues:
        dentro, fuera = internas[internas.pliegue_interno == k], internas[internas.pliegue_interno != k]
        u = UMBRAL_ALARMA
        if f['umbral'] == 'propio':
            u = umbral_propio(_notas_calma_suaves(fuera[fuera.clase != clase_positiva], f['suavizado_s']))
        # ¿Se avisa la crisis que quedó fuera?
        pre = dentro[dentro.clase == clase_positiva]
        if len(pre):
            fin, nota = _suaves(pre, f['suavizado_s'])
            avisadas += bool(alarmas(fin, nota, u).any())
        # ¿Suena en las piezas de calma que quedaron fuera? (cada pieza en frío)
        for _, p in dentro[dentro.clase != clase_positiva].groupby('pieza'):
            fin, nota = _suaves(p, f['suavizado_s'])
            piezas += 1
            suenan += bool(alarmas(fin, nota, u).any())
    p5 = suenan / piezas if piezas else np.nan
    p30 = 1 - (1 - p5) ** (SOP_S / PIEZA_CALMA_S) if piezas else np.nan
    sensibilidad = avisadas / len(pliegues) if pliegues else np.nan
    calma = internas[internas.clase != clase_positiva]
    u_examen = umbral_propio(_notas_calma_suaves(calma, f['suavizado_s'])) if f['umbral'] == 'propio' else UMBRAL_ALARMA
    return {'sensibilidad': sensibilidad, 'p_azar': p30, 'ganancia': sensibilidad - p30, 'umbral': u_examen}


def elegir_formas(notas_internas, formas=tuple(FORMAS), clase_positiva='preictal', progreso=None):
    """La forma elegida para cada ronda, con lo que midió cada forma en las minirrondas de su estudio.

    Devuelve un DataFrame con una fila por (esquema, niño, ronda): crisis_estudio, y para cada forma X:
    sensibilidad_X, p_azar_X, ganancia_X, umbral_X; además 'elegida' y 'motivo'.
    """
    filas = []
    grupos = list(notas_internas.groupby(['esquema', 'patient', 'ronda']))
    for (esquema, paciente, ronda), g in (grupos if progreso is None else progreso(grupos)):
        fila = {'esquema': esquema, 'patient': paciente, 'ronda': ronda,
                'crisis_estudio': g[g.clase == clase_positiva].pliegue_interno.nunique()}
        for forma in formas:
            for clave, valor in medir_forma(g, forma, clase_positiva).items():
                fila[f'{clave}_{forma}'] = valor
        if fila['crisis_estudio'] < MIN_CRISIS_ELEGIR:
            fila['elegida'], fila['motivo'] = FORMA_POR_DEFECTO, f'por defecto: menos de {MIN_CRISIS_ELEGIR} crisis en el estudio'
        else:
            orden = [f for f in ORDEN_DESEMPATE if f in formas]
            mejor = max(orden, key=lambda f: (np.nan_to_num(fila[f'ganancia_{f}'], nan=-9), -orden.index(f)))
            fila['elegida'], fila['motivo'] = mejor, 'la de más ganancia en las minirrondas'
        filas.append(fila)
    return pd.DataFrame(filas)


def resultado_forma(notas, eleccion, forma, clase_positiva='preictal'):
    """El examen de cada ronda con una forma: (resumen por ronda, ventanas de calma por ronda), con columna 'forma'.

    El umbral de cada ronda es 0,5 (formas con umbral fijo) o el umbral propio que salió de su estudio (eleccion).
    """
    f = FORMAS[forma]
    umbrales = {(e, p, r): (u if f['umbral'] == 'propio' else UMBRAL_ALARMA)
                for e, p, r, u in eleccion[['esquema', 'patient', 'ronda', f'umbral_{forma}']].itertuples(index=False)}
    notas = notas[notas.set_index(['esquema', 'patient', 'ronda']).index.isin(list(umbrales))]
    por_ronda, _ = resumen_rondas(notas, clase_positiva, suavizado_s=f['suavizado_s'], umbral_por_ronda=umbrales)
    ventanas = ventanas_calma(notas, clase_positiva, suavizado_s=f['suavizado_s'], umbral_por_ronda=umbrales)
    return por_ronda.assign(forma=forma), ventanas.assign(forma=forma)


def resumen_ninos_con_azar(por_ronda, ventanas, auc_tabla, alfa=ALFA):
    """Junta las rondas de cada niño (las que se pasen: una forma, o la elegida en cada ronda) y hace la prueba del azar.

    auc_tabla: auc_ninos() con 'techo_azar' (no depende de la forma de alarmar). Devuelve la tabla por niño con el
    veredicto (binomial con `alfa` y AUC por encima de su techo).
    """
    ninos = resumen_ninos(por_ronda)
    v = ventanas.groupby(['esquema', 'patient'])[['suenan', 'ventanas']].sum()
    p_aviso = v.suenan / v.ventanas.where(v.ventanas > 0)
    t = comparar_con_azar(ninos, p_aviso).assign(ventanas_calma=v.ventanas).join(auc_tabla)
    t['veredicto'] = veredicto_final(t, alfa)
    return t


def examinar_con_forma_elegida(notas, internas, clase_positiva='preictal', alfa=ALFA, progreso=None):
    """Todo el camino de F03.03.CHB en una llamada, para las notas de cualquier modelo (las redes de F03.04/F03.05.CHB).

    1. Elige la forma de cada ronda con las notas de prueba del estudio (internas).
    2. AUC y techo del azar de cada niño (auc_ninos, techo_auc_azar).
    3. Aplica cada forma fija al examen y, en cada ronda, se queda con la elegida.
    4. Junta las rondas de cada niño y hace la prueba del azar.

    Devuelve un dict con: eleccion, auc_tabla, por_forma (tabla por niño de cada forma fija), por_ronda, ventanas y
    ninos (el resultado principal, con 'formas_elegidas').
    """
    from tfm_comun.prediccion.azar_prediccion import auc_ninos, techo_auc_azar
    eleccion = elegir_formas(internas, clase_positiva=clase_positiva, progreso=progreso)
    auc_tabla = auc_ninos(notas, clase_positiva)
    auc_tabla['techo_azar'] = techo_auc_azar(notas, clase_positiva)[0]
    rondas_forma, ventanas_forma, por_forma = {}, {}, {}
    for forma in FORMAS:
        rondas_forma[forma], ventanas_forma[forma] = resultado_forma(notas, eleccion, forma, clase_positiva)
        por_forma[forma] = resumen_ninos_con_azar(rondas_forma[forma], ventanas_forma[forma], auc_tabla, alfa)
    clave = ['esquema', 'patient', 'ronda']
    elegida = eleccion[clave + ['elegida']]
    por_ronda = pd.concat(rondas_forma.values()).merge(elegida, on=clave).query('forma == elegida').drop(columns='elegida')
    ventanas = pd.concat(ventanas_forma.values()).merge(elegida, on=clave).query('forma == elegida').drop(columns='elegida')
    ninos = resumen_ninos_con_azar(por_ronda, ventanas, auc_tabla, alfa)
    ninos['formas_elegidas'] = eleccion.groupby(['esquema', 'patient']).elegida.agg(lambda s: ''.join(sorted(s)))
    return {'eleccion': eleccion, 'auc_tabla': auc_tabla, 'por_forma': por_forma, 'por_ronda': por_ronda,
            'ventanas': ventanas, 'ninos': ninos}


def examinar_con_forma_fija(notas, forma=FORMA_POR_DEFECTO, clase_positiva='preictal', alfa=ALFA):
    """Como examinar_con_forma_elegida(), pero con UNA forma fija para todas las rondas, decidida antes de mirar.

    Para modelos muy lentos (la DCRNN de F03.07.CHB), en los que hacer minirrondas multiplica el tiempo por 5-6. Solo
    formas de umbral fijo (A o B): las de umbral propio (C, D) necesitan la calma del estudio, que sale de las
    minirrondas. Devuelve el mismo dict que examinar_con_forma_elegida().
    """
    from tfm_comun.prediccion.azar_prediccion import auc_ninos, techo_auc_azar
    assert FORMAS[forma]['umbral'] == 'fijo', f'La forma {forma} necesita minirrondas: usa A o B.'
    eleccion = notas[['esquema', 'patient', 'ronda']].drop_duplicates().reset_index(drop=True)
    eleccion = eleccion.assign(crisis_estudio=np.nan, elegida=forma, motivo='forma fija (sin minirrondas)',
                               **{f'umbral_{f}': UMBRAL_ALARMA for f in FORMAS})
    auc_tabla = auc_ninos(notas, clase_positiva)
    auc_tabla['techo_azar'] = techo_auc_azar(notas, clase_positiva)[0]
    por_ronda, ventanas = resultado_forma(notas, eleccion, forma, clase_positiva)
    ninos = resumen_ninos_con_azar(por_ronda, ventanas, auc_tabla, alfa)
    ninos['formas_elegidas'] = eleccion.groupby(['esquema', 'patient']).elegida.agg(lambda s: ''.join(sorted(s)))
    return {'eleccion': eleccion, 'auc_tabla': auc_tabla, 'por_forma': {forma: ninos}, 'por_ronda': por_ronda,
            'ventanas': ventanas, 'ninos': ninos}
