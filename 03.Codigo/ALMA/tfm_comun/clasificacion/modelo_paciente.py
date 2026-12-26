"""Adaptar el sistema a cada paciente con una crisis confirmada por el neurólogo (F05.31.TUSZ). Idea de Dani, 2026-12-23.

Motivo para cambiar: que cambie qué crisis se confirman, cómo se usa esa respuesta o cuándo se acepta.

Un modelo entero por paciente no es posible: casi nadie tiene bastantes crisis de los dos tipos. Aquí el neurólogo confirma UNA
crisis y su tipo empuja la balanza de las siguientes (balanza: positivo = generalizada, negativo = focal):
        balanza nueva = balanza del sistema + peso × (+1 si se confirmó generalizada, -1 si focal)
    FORMAS                 qué se confirma: la primera del paciente, o la primera de cada sesión
    confirmar()            qué crisis se confirman y qué se sabe en cada una de las demás. Nunca se usa una crisis posterior
    elegir_pesos()         el peso, por turnos: para examinar un pliegue se elige con los otros cuatro
    aplicar()              la balanza nueva
    juzgar()               la regla, fijada el 2026-12-23
Solo cuentan las focales y generalizadas: las ausencias las decide su especialista y no se confirman aquí.
La crisis confirmada NO se examina: sería regalar la respuesta.

⚠️ Con la primera forma ya se había visto una mejora con estas mismas crisis antes de escribir la regla: hay que declararlo.
"""

import numpy as np
import pandas as pd

from tfm_comun.clasificacion import focal_o_generalizada as FG
from tfm_comun.clasificacion import tipo_sesion as TS
from tfm_comun.clasificacion.focal_generalizada import media_f1
from tfm_comun.clasificacion.juzgar_mejora import diferencia
from tfm_comun.clasificacion.regla_mejora import CLASES_QUE_DECIDEN

FORMAS = ('la primera del paciente', 'la primera de cada sesión')
PESOS = (0.5, 1, 2, 3, 4)           # lista escrita antes de ejecutar
NIVEL = 0.975                       # más exigente que el 95 %, porque se prueban dos formas
MEJORA_MINIMA = 0.02


def en_orden(clips):
    """La posición de cada crisis en la historia de su paciente: sesión, fichero y segundo en que empieza."""
    cuando = clips.clip_desde_edf_s + clips.posicion_s
    clave = pd.DataFrame({'patient': clips.patient, 'session': clips.session.astype(str), 'file': clips.file, 'cuando': cuando,
                          'crisis': clips.crisis_original}).drop_duplicates('crisis').sort_values(['patient', 'session', 'file', 'cuando'], kind='stable')
    return clips.crisis_original.map(dict(zip(clave.crisis, range(len(clave))))).to_numpy()


def confirmar(clips, forma, dicho=None):
    """(confirmada, se_sabe): si la crisis es la que se confirma, y qué se sabe al llegar a ella (+1, -1 o 0 = nada).

    dicho: el tipo que se da por bueno en cada fila. Por defecto, el de TUSZ (el del neurólogo). Los controles dan otro.
    La primera focal o generalizada se elige siempre con la etiqueta de TUSZ, para examinar las mismas crisis en todos los casos.
    """
    orden, dicho = en_orden(clips), clips.clase_tang.to_numpy() if dicho is None else np.asarray(dicho)
    grupo = clips.patient.to_numpy() if forma == FORMAS[0] else TS.nombre_sesion(clips)
    sirve = clips.clase_tang.isin(CLASES_QUE_DECIDEN).to_numpy()
    primera = pd.Series(np.where(sirve, orden, np.inf)).groupby(grupo).transform('min').to_numpy()
    confirmada = sirve & (orden == primera)
    valor = pd.Series(np.where(confirmada, np.where(dicho == 'GN', 1.0, -1.0), np.nan)).groupby(grupo).transform('mean').to_numpy()
    return confirmada, np.where(np.isfinite(primera) & (orden > primera), valor, 0.0)


def a_examen(confirmada, se_sabe):
    """Las crisis que se examinan: las que llegan después de una confirmada."""
    return ~confirmada & (se_sabe != 0)


def aplicar(lado, se_sabe, peso):
    return lado + np.asarray(peso) * se_sabe


def elegir_pesos(notas, lado, se_sabe, examen):
    """({pliegue: peso}, tabla). notas, lado, se_sabe, examen: con el clip del inicio. Decide la AUC por paciente."""
    pliegue, filas = notas.pliegue.to_numpy(), {}
    for w in PESOS:
        n = FG.juntar(notas, aplicar(lado, se_sabe, w), 'prueba')
        filas[w] = {int(k): TS.auc_por_paciente(n[examen & (pliegue != k)]) for k in np.unique(pliegue)}
    tabla = pd.DataFrame(filas).T.rename_axis('peso')
    return {k: float(tabla[k].idxmax()) for k in tabla.columns}, tabla


def solo_repetir(lado, se_sabe):
    """El control sin EEG: contestar siempre el tipo confirmado. (La balanza solo desempata, sin cambiar la respuesta.)"""
    return np.where(se_sabe != 0, 10 * se_sabe + np.tanh(lado), lado)


def con_otro_paciente(clips, forma, semilla):
    """El control barajado: cada paciente recibe la respuesta confirmada de otro. Devuelve se_sabe."""
    confirmada, se_sabe = confirmar(clips, forma)
    pacientes = np.unique(clips.patient[se_sabe != 0])
    primero = pd.Series(se_sabe[se_sabe != 0]).groupby(clips.patient[se_sabe != 0].to_numpy()).first().reindex(pacientes).to_numpy()
    cambio = dict(zip(pacientes, np.random.default_rng(semilla).permutation(primero)))
    return np.where(se_sabe != 0, clips.patient.map(cambio).fillna(0).to_numpy(float), 0.0)


def juzgar(nuevas, antes):
    """(tabla, se_acepta) de una forma. nuevas, antes: {'inicio', 'desplazados': notas SOLO de las crisis que se examinan}."""
    def texto(v):
        return f'{v:+.3f}'.replace('.', ',')
    con = '{} [{}, {}]'
    f = {e: diferencia(nuevas[e], antes[e], NIVEL) for e in ('inicio', 'desplazados')}
    auc = TS.diferencia_auc(nuevas['inicio'], antes['inicio'], NIVEL)
    filas = [(f'a) la media F1 CF-GN sube al menos {texto(MEJORA_MINIMA)[1:]}', texto(f['inicio'][0]), f['inicio'][0] >= MEJORA_MINIMA),
             ('b) y no es suerte (intervalo por encima de 0)', con.format(*map(texto, f['inicio'])), f['inicio'][1] > 0),
             ('c) la AUC por paciente sube y no es suerte', con.format(*map(texto, auc)), auc[1] > 0),
             ('d) con los clips desplazados también sube y no es suerte', con.format(*map(texto, f['desplazados'])), f['desplazados'][1] > 0)]
    tabla = pd.DataFrame(filas, columns=['condición', 'resultado', 'cumple']).set_index('condición')
    tabla['cumple'] = tabla.cumple.astype(bool)
    return tabla, bool(tabla.cumple.all())
