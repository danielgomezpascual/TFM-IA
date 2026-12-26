"""
El detector GENERAL de 🏥 TUSZ sobre las mismas ausencias, con las notas que ya dejó guardadas (sin entrenar nada).

Motivo para cambiar: que cambie de dónde salen las notas del detector general para la comparación.

Qué se usa: las notas por pliegues de F03.02.TUSZ (XGBoost) y de F03.05.TUSZ (DCRNN d0), mezcladas a partes iguales por
rangos, como el detector oficial (deteccion/comparacion.mezcla_rangos). En esos pliegues (F02.03.TUSZ) cada paciente
de 🔵 train + 🟡 dev se examinó con un modelo que no le había visto: es la misma condición que en la rama de las
ausencias, aunque los pliegues no son los mismos.

Diferencias que hay que tener presentes al comparar (se dicen en el notebook):
    - el detector general mira clips de 12 s y la rama de las ausencias, de 4 s;
    - su 💤 está a más de 5 min de las crisis (el de la rama, a más de 60 s): su 💤 es algo más "fácil".
Se compara lo que le importa al paciente: qué AUSENCIAS se detectan, con la misma especificidad en el 💤 de cada uno.
"""

import pandas as pd

from tfm_comun.deteccion.comparacion import juntar_notas, mezcla_rangos

CARPETA_XGBOOST = '02_linea_base'
FICHERO_XGBOOST = 'notas_pliegues_{corpus}.csv'
CARPETA_DCRNN = '05_dcrnn'
FICHERO_DCRNN = 'notas_d0_cero_global_{corpus}.csv'
NOMBRE = 'general'


def rutas(carpeta_fase, corpus='tusz'):
    """Las dos tablas de notas que hacen falta: [(ruta, notebook, para qué)] (para entradas_disponibles)."""
    return [(carpeta_fase / CARPETA_XGBOOST / FICHERO_XGBOOST.format(corpus=corpus), 'F03.02.TUSZ',
             'notas por pliegues del XGBoost general'),
            (carpeta_fase / CARPETA_DCRNN / FICHERO_DCRNN.format(corpus=corpus), 'F03.05.TUSZ',
             'notas por pliegues de la DCRNN general (d0)')]


def notas_general(carpeta_fase, pacientes, corpus='tusz'):
    """Notas del detector general (mezcla DCRNN + XGBoost) en los pliegues, solo de `pacientes`.

    Devuelve: DataFrame con una fila por clip de 12 s: patient, file, clase ('ictal'/'interictal'), tipo, crisis_id,
        'desde_edf_s' y 'hasta_edf_s' (dónde está el clip en su EDF) y 'nota'.
    """
    leer = lambda ruta: pd.read_csv(ruta, low_memory=False)
    (rx, _, _), (rd, _, _) = rutas(carpeta_fase, corpus)
    x, d = leer(rx), leer(rd)
    x, d = x[x.examen.str.startswith('pliegue')], d[d.examen.str.startswith('pliegue')]
    juntas = juntar_notas(x, d, 'xgboost', 'dcrnn')
    juntas['nota'] = mezcla_rangos(juntas, 'xgboost', 'dcrnn')
    donde = x[['id_clip', 'file', 'id_tramo', 'clip_desde_s', 'segundos']].drop_duplicates('id_clip')
    juntas = juntas.merge(donde, on='id_clip', how='left')
    # id_tramo = <fichero>_<clase>_<inicio del tramo en ms> (senal/senales.id_tramo)
    inicio_tramo = juntas.id_tramo.str.rsplit('_', n=1).str[1].astype(float) / 1000
    juntas['desde_edf_s'] = inicio_tramo + juntas.clip_desde_s
    juntas['hasta_edf_s'] = juntas.desde_edf_s + juntas.segundos
    return juntas[juntas.patient.isin(pacientes)].reset_index(drop=True)


def marcar_dudosos(notas, descargas):
    """Máscara de los clips 💤 del detector general que tocan una descarga dudosa (F03.14.TUSZ), con la misma regla
    que la rama: así los dos detectores se comparan sin los mismos trozos dudosos."""
    marca = pd.Series(False, index=notas.index)
    por_fichero = {f: list(zip(g.inicio_s, g.fin_s)) for f, g in descargas.groupby('file')}
    for f, g in notas[notas.clase.eq('interictal')].groupby('file'):
        for a, b in por_fichero.get(f, []):
            marca.loc[g.index] |= (g.desde_edf_s < b) & (g.hasta_edf_s > a)
    return marca.to_numpy()
