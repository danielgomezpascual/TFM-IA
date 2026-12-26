"""Tres opiniones juntas para decidir focal o generalizada: el sistema, la votación del minuto y el mapa de la extensión (F05.37.TUSZ).

Motivo para cambiar: que cambie qué opiniones se juntan, de quién aprende el lector nuevo o cuándo se acepta.

    sistema definitivo (12 s) ──────────────┐
    votación del primer minuto (F05.34) ────┼──► media de las tres balanzas ──► focal o generalizada
    mapa y forma (F05.36), lector nuevo ────┘
El lector nuevo aprende de las focales Y de las generalizadas (el de F05.36, solo de las focales). Riesgo: en casi todas las
generalizadas TUSZ marca todos los canales, así que su mapa ya es en parte una opinión sobre el tipo. No es trampa porque nunca ha
visto al paciente que examina, ni a los que enseñan al que decide (mapa_extension.lectores y mapas).
"""

import numpy as np
import pandas as pd

from tfm_comun.clasificacion import focal_o_generalizada as FG
from tfm_comun.clasificacion import mapa_extension as MX
from tfm_comun.clasificacion import tipo_sesion as TS
from tfm_comun.clasificacion.focal_generalizada import media_f1
from tfm_comun.clasificacion.juzgar_mejora import diferencia
from tfm_comun.clasificacion.regla_mejora import CLASES_QUE_DECIDEN

CANDIDATA, YA_VISTA, SIN_MAPA = 'los tres, lector nuevo', 'los tres, lector de F05.36', 'sistema y votación'
DEL_MAPA = 'mapa y forma'
NIVEL = 0.975                                     # dos combinaciones miradas (la nueva y la ya vista): más exigente que el 95 %


def lectores_dos_tipos(rasgos, marcas, tabla, crisis, avisar=None):
    """Los 15 lectores de F05.36, con los mismos ajustes y las mismas parejas de pliegues, aprendiendo también de las generalizadas."""
    ensenan = crisis.assign(clase_tang=np.where(crisis.clase_tang.isin(CLASES_QUE_DECIDEN), 'CF', 'no enseña'))   # 'CF' es la marca de "enseña" en MX.lectores
    return MX.lectores(rasgos, marcas, tabla, ensenan, avisar=avisar)


def juntar(sistema, votacion, mapa_nuevo, mapa_antes):
    """{nombre: notas}. sistema: las notas del sistema definitivo; las otras tres, balanzas de cada crisis (sin el sistema dentro)."""
    s = FG.lado_del_sistema(sistema)
    lados = {CANDIDATA: (s + votacion + mapa_nuevo) / 3, YA_VISTA: (s + votacion + mapa_antes) / 3, SIN_MAPA: (s + votacion) / 2}
    return {q: FG.juntar(sistema, lado, q) for q, lado in lados.items()}


def juzgar(notas, sistema):
    """(tabla, se_acepta). La regla, fijada el 2026-12-24 antes de ejecutar. Solo se juzga la candidata nueva."""
    def texto(v):
        return f'{v:+.3f}'.replace('.', ',')
    def con(d):
        return '{} [{}, {}]'.format(*map(texto, d))
    n = notas[CANDIDATA]
    auc, f1, uno = TS.diferencia_auc(n, sistema, NIVEL), diferencia(n, sistema, NIVEL), MX.sin_cada_paciente(n, sistema)
    gana = {q: (TS.auc_por_paciente(n) - TS.auc_por_paciente(notas[q]), media_f1(n) - media_f1(notas[q])) for q in (SIN_MAPA, YA_VISTA)}
    filas = [('a) la AUC por paciente sube y no es suerte', con(auc), auc[1] > 0),
             ('b) la media F1 CF-GN sube y no es suerte', con(f1), f1[1] > 0),
             *[(f'{letra}) gana a "{q}" en las dos cifras', f'AUC {texto(gana[q][0])} · F1 {texto(gana[q][1])}', min(gana[q]) > 0) for letra, q in (('c', SIN_MAPA), ('d', YA_VISTA))],
             ('e) sigue subiendo quite al paciente que quite', f'lo peor, sin {uno.index[0]}: {texto(uno.iloc[0])}', uno.iloc[0] > 0)]
    tabla = pd.DataFrame(filas, columns=['condición', 'resultado', 'cumple']).set_index('condición')
    tabla['cumple'] = tabla.cumple.astype(bool)
    return tabla, bool(tabla.cumple.all())
