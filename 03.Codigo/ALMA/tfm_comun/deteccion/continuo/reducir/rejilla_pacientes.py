"""
Probar reglas guardando las cuentas de CADA PACIENTE, elegir con el criterio y calcular la cifra por pliegues
(F03.08.TUSZ).

Motivo para cambiar: que cambie cómo se elige una opción y su regla, o cómo se calcula la cifra honesta por pliegues.

¿Por qué por paciente? Con las cuentas de cada paciente (crisis, detectadas, falsas alarmas, horas) se puede sumar
cualquier grupo de pacientes sin repetir nada. Así sale gratis la CIFRA POR PLIEGUES: se reparten los pacientes en 5
grupos; para cada grupo, la opción y la regla se eligen con los OTROS 4 y se cuentan en él. Sumando los 5 grupos sale
una cifra de 🟡 dev en la que nadie se ha examinado con la regla que eligió para sí mismo.
"""

import numpy as np
import pandas as pd

from tfm_comun.deteccion.continuo.alarmas import medir, por_paciente
from tfm_comun.deteccion.continuo.parametros import HORAS_DIA, MAX_FALSAS_24H
from tfm_comun.deteccion.continuo.reducir.parametros import (BAJADA_FALSAS_MINIMA, LIMITES_FALSAS_24H, MEJORA_MINIMA, PLIEGUES,
                                                             SEMILLA_PLIEGUES, SUBIDA_FALSAS_MAXIMA)

CLAVE = ['opcion', 'umbral', 'seguidos', 'fusion_s']


def rejilla_con_pacientes(generar, clips, crisis, horas, umbrales, seguidos, fusiones, opcion='base', progreso=None):
    """Todas las reglas de la rejilla para UNA opción.

    Parámetros:
        generar: función (umbral, seguidos, fusion_s) -> DataFrame de alarmas (file, inicio_s, fin_s, aviso_s).
    Devuelve: (global, pacientes): una fila por regla con sus cifras (como alarmas.rejilla) y una fila por regla y
    paciente con sus cuentas (crisis, detectadas, falsas, horas).
    """
    reglas = [(u, s, f) for u in umbrales for s in seguidos for f in fusiones]
    filas, partes = [], []
    for u, s, f in (reglas if progreso is None else progreso(reglas, leave=False, desc=str(opcion))):
        cif, por_crisis, al = medir(generar(u, s, f), crisis, horas)
        filas.append({'opcion': opcion, 'umbral': u, 'seguidos': s, 'fusion_s': f, **cif})
        pp = por_paciente(clips, al, crisis, por_crisis)[['horas', 'crisis', 'detectadas', 'falsas']]
        partes.append(pp.rename_axis('patient').reset_index().assign(opcion=opcion, umbral=u, seguidos=s, fusion_s=f))
    return pd.DataFrame(filas), pd.concat(partes, ignore_index=True)


def elegir_opcion(tabla, max_falsas_24h=MAX_FALSAS_24H):
    """La mejor opción y regla con como mucho max_falsas_24h: más crisis -> menos falsas -> menos retraso -> la más
    sencilla (orden de las opciones, menos seguidos, menos fusión). Devuelve la fila (Serie) o None."""
    t = tabla[tabla.falsas_24h <= max_falsas_24h + 1e-9].copy()
    if t.empty:
        return None
    t['_orden'] = pd.Categorical(t.opcion, categories=list(dict.fromkeys(tabla.opcion))).codes
    claves = ['detectadas', 'falsas_24h', 'retraso_mediano_s', '_orden', 'seguidos', 'fusion_s']
    return t.sort_values(claves, ascending=[False, True, True, True, True, True]).iloc[0].drop('_orden')


def puntos_de_trabajo(tabla, limites=LIMITES_FALSAS_24H):
    """Lo mejor que se consigue con cada límite de falsas alarmas: una fila por límite."""
    filas = []
    for lim in limites:
        fila = elegir_opcion(tabla, lim)
        filas.append({'limite_24h': lim, **({} if fila is None else fila.to_dict())})
    return pd.DataFrame(filas).set_index('limite_24h')


def pliegues_pacientes(pacientes_crisis, pliegues=PLIEGUES, semilla=SEMILLA_PLIEGUES):
    """Reparte los pacientes en `pliegues` grupos equilibrados en crisis (se ordenan por crisis y se reparten como
    cartas, con un desorden fijo). pacientes_crisis: Serie paciente -> nº de crisis. Devuelve Serie paciente -> grupo."""
    rng = np.random.default_rng(semilla)
    orden = pacientes_crisis.sample(frac=1, random_state=int(rng.integers(1_000_000))).sort_values(ascending=False,
                                                                                                    kind='stable')
    return pd.Series(np.arange(len(orden)) % pliegues, index=orden.index, name='pliegue')


def _sumar(pacientes, quienes):
    t = pacientes[pacientes.patient.isin(quienes)].groupby(CLAVE, sort=False)[['horas', 'crisis', 'detectadas',
                                                                                 'falsas']].sum()
    t['sensibilidad'] = t.detectadas / t.crisis.where(t.crisis > 0)
    t['falsas_24h'] = t.falsas / t.horas * HORAS_DIA
    t['retraso_mediano_s'] = 0.0                                     # en los pliegues no se desempata por retraso
    return t.reset_index()


def cifra_por_pliegues(pacientes, grupo, max_falsas_24h=MAX_FALSAS_24H):
    """La cifra honesta: para cada pliegue, la opción y la regla se eligen con los demás y se cuentan en él.

    Parámetros:
        pacientes: la tabla por paciente de rejilla_con_pacientes (de una o varias opciones, juntas).
        grupo: pliegues_pacientes().
    Devuelve: (cifras, elegidas): un diccionario (crisis, detectadas, sensibilidad, falsas, horas, falsas_24h) y una
    tabla con la opción y regla elegida en cada pliegue y lo que dio.
    """
    filas = []
    for g in sorted(grupo.unique()):
        dentro, fuera = grupo.index[grupo == g], grupo.index[grupo != g]
        fila = elegir_opcion(_sumar(pacientes, fuera), max_falsas_24h)
        if fila is None:
            continue
        examen = _sumar(pacientes, dentro)
        r = examen[(examen[CLAVE] == fila[CLAVE].values).all(axis=1)].iloc[0]
        filas.append({'pliegue': g, **fila[CLAVE].to_dict(), 'crisis': r.crisis, 'detectadas': r.detectadas,
                      'falsas': r.falsas, 'horas': r.horas})
    elegidas = pd.DataFrame(filas)
    total = elegidas[['crisis', 'detectadas', 'falsas', 'horas']].sum()
    cifras = {'crisis': int(total.crisis), 'detectadas': int(total.detectadas),
              'sensibilidad': total.detectadas / total.crisis if total.crisis else np.nan,
              'falsas': int(total.falsas), 'horas': float(total.horas),
              'falsas_24h': total.falsas / total.horas * HORAS_DIA if total.horas else np.nan}
    return cifras, elegidas


def mejora(nuevo, anterior, mejora_minima=MEJORA_MINIMA, subida_maxima=SUBIDA_FALSAS_MAXIMA,
           bajada_minima=BAJADA_FALSAS_MINIMA):
    """¿Se queda el cambio? Compara dos cifras por pliegues (diccionarios de cifra_por_pliegues).

    Devuelve: (se_queda, motivo). Se queda si detecta al menos `mejora_minima` crisis más sin subir las falsas alarmas
    más de `subida_maxima`, o si detecta las mismas o más con al menos `bajada_minima` menos falsas alarmas.
    """
    mas_crisis = nuevo['detectadas'] - anterior['detectadas']
    cambio_falsas = nuevo['falsas_24h'] / anterior['falsas_24h'] - 1 if anterior['falsas_24h'] > 0 else 0.0
    texto = f'{mas_crisis:+d} crisis · {100 * cambio_falsas:+.0f} % falsas alarmas'
    if mas_crisis >= mejora_minima and cambio_falsas <= subida_maxima:
        return True, f'más crisis ({texto})'
    if mas_crisis >= 0 and cambio_falsas <= -bajada_minima:
        return True, f'menos falsas alarmas ({texto})'
    return False, f'no mejora bastante ({texto})'


def mejor_cadena(resultados, max_falsas_24h=MAX_FALSAS_24H):
    """La cadena elegida con el CRITERIO DIRECTO, sobre la cifra por pliegues (F03.08.TUSZ, §6b).

    Parámetros:
        resultados: DataFrame con una fila por cadena y las columnas 'cadena', 'n_cambios', 'pliegues: crisis' y
            'pliegues: falsas / 24 h'.
    Regla: entre las cadenas con como mucho max_falsas_24h falsas alarmas al día (por pliegues), la que más crisis
    detecta; con empate, la de menos falsas alarmas y, después, la más sencilla (menos cambios). Si ninguna cumple,
    la de menos falsas alarmas. Sin la regla del +10 % de la escalera: el propio criterio ya limita las falsas alarmas.
    Devuelve el nombre de la cadena.
    """
    r = resultados.copy()
    cumplen = r[r['pliegues: falsas / 24 h'] <= max_falsas_24h + 1e-9]
    if cumplen.empty:
        return r.sort_values(['pliegues: falsas / 24 h', 'n_cambios']).cadena.iloc[0]
    return cumplen.sort_values(['pliegues: crisis', 'pliegues: falsas / 24 h', 'n_cambios'],
                               ascending=[False, True, True]).cadena.iloc[0]
