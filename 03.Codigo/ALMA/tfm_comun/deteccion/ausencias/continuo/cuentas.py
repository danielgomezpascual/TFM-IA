"""
De unas alarmas a las CUENTAS de cada paciente: ausencias avisadas, otras crisis avisadas y falsas alarmas.

Motivo para cambiar: que cambie cómo se cuenta una ausencia avisada o una falsa alarma.

Cómo se cuenta (el estándar de 🏥 TUSZ, "any-overlap", como F03.07.TUSZ):
    - Una ausencia está AVISADA si alguna alarma la toca, aunque sea un segundo. RETRASO: desde que empieza hasta que
      salta la alarma.
    - Una alarma que toca una crisis de OTRO tipo no es falsa (hay una crisis de verdad), pero no suma ausencias.
    - Una alarma que no toca ninguna crisis:
        · si toca una DESCARGA DUDOSA (posible punta-onda sin anotar, F03.14.TUSZ): "dudosa" (no se sabe si es falsa);
        · si no: FALSA.
Antes de contar, las alarmas de más de 5 min se trocean (parametros.DURACION_MAX_ALARMA_S): sonar siempre no sale gratis.
Con las cuentas de cada paciente se puede sumar cualquier grupo de pacientes sin repetir nada (como en F03.08.TUSZ).
"""

import numpy as np
import pandas as pd

from tfm_comun.deteccion.ausencias.continuo.alarmas_rama import trocear
from tfm_comun.deteccion.ausencias.continuo.parametros import DURACION_MAX_ALARMA_S
from tfm_comun.deteccion.continuo.alarmas import medir


def toca(al, tramos):
    """Máscara de las alarmas que se solapan con algún tramo (tabla con file, inicio_s, fin_s) del mismo fichero."""
    marca = np.zeros(len(al), dtype=bool)
    if len(al) == 0 or len(tramos) == 0:
        return marca
    por_fichero = {f: (g.inicio_s.to_numpy(float), g.fin_s.to_numpy(float)) for f, g in tramos.groupby('file')}
    a = al.reset_index(drop=True)
    for f, g in a.groupby('file'):
        if f not in por_fichero:
            continue
        ini, fin = por_fichero[f]
        i, s = g.inicio_s.to_numpy(float)[:, None], g.fin_s.to_numpy(float)[:, None]
        marca[g.index.to_numpy()] = ((i < fin[None, :]) & (s > ini[None, :])).any(axis=1)
    return marca


def cuentas(al, crisis, objetivo, descargas, horas, paciente_de, max_s=DURACION_MAX_ALARMA_S):
    """Las cuentas de unas alarmas.

    Parámetros:
        al: alarmas (file, inicio_s, fin_s, aviso_s). crisis: TODAS las crisis anotadas de esos ficheros (file,
            crisis_id, inicio_s, fin_s). objetivo: los crisis_id de las ausencias que se quieren avisar.
        descargas: descargas dudosas (file, inicio_s, fin_s). horas: Serie {paciente: horas de EEG}.
        paciente_de: Serie {fichero: paciente}. max_s: las alarmas más largas se trocean (alarmas_rama.trocear).
    Devuelve: (pacientes, por_crisis): una fila por paciente (horas, ausencias, avisadas, otras, otras_avisadas,
        falsas, dudosas, segundos_alarma) y una fila por crisis (crisis_id, detectada, retraso_s, patient).
    """
    al = trocear(al, max_s)
    _, por_crisis, marcadas = medir(al, crisis, float(horas.sum()))
    falsa = marcadas.falsa.to_numpy(bool)
    dudosa = falsa & toca(marcadas, descargas)
    marcadas = marcadas.assign(falsa=falsa & ~dudosa, dudosa=dudosa)
    c = crisis[['crisis_id', 'file']].merge(por_crisis, on='crisis_id')
    c['patient'] = c.file.map(paciente_de)
    c['es_objetivo'] = c.crisis_id.isin(set(objetivo))
    t = pd.DataFrame({'horas': horas.astype(float)})
    t['ausencias'] = c[c.es_objetivo].groupby('patient').size()
    t['avisadas'] = c[c.es_objetivo].groupby('patient').detectada.sum()
    t['otras'] = c[~c.es_objetivo].groupby('patient').size()
    t['otras_avisadas'] = c[~c.es_objetivo].groupby('patient').detectada.sum()
    de_alarma = marcadas.file.map(paciente_de)
    t['falsas'] = de_alarma[marcadas.falsa].value_counts()
    t['dudosas'] = de_alarma[marcadas.dudosa].value_counts()
    t['segundos_alarma'] = (marcadas.fin_s - marcadas.inicio_s).groupby(de_alarma).sum()
    t = t.fillna(0)
    enteras = ['ausencias', 'avisadas', 'otras', 'otras_avisadas', 'falsas', 'dudosas']
    t[enteras] = t[enteras].astype(int)
    return t.rename_axis('patient'), por_crisis.assign(patient=por_crisis.crisis_id.map(c.set_index('crisis_id').patient))


def falsas_de(t, variante):
    """Las falsas alarmas de una tabla de cuentas según la variante: 'sin dudosas' o 'con dudosas' (las suma)."""
    return t.falsas + (t.dudosas if variante == 'con dudosas' else 0)
