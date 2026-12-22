"""
MEZCLAR las notas de dos modelos (F03.09.CHB): XGBoost y una GRU, minuto a minuto.

Motivo para cambiar: que cambie la regla de mezcla o su peso (siempre ANTES de mirar el examen).

Imagen: fase_03_prediccion/chbmit/img/mezclar_dos_modelos.png

La regla, fijada antes de mirar:
    nota_mezcla = (1 - PESO_RED) · nota_xgboost + PESO_RED · nota_red        con PESO_RED = 0,5

Por qué la MEDIA DE NOTAS y no la media de rangos: las dos notas ya son probabilidades entre 0 y 1 entrenadas con
las clases equilibradas, así que 0,5 significa lo mismo en las dos. La media conserva esa escala, y las formas de
alarmar A y B (umbral fijo de 0,5) siguen teniendo sentido. Con rangos, 0,5 sería "la mediana", y A/B pitarían sin
parar. Las formas C y D, con umbral propio, se adaptan solas a cualquier escala.

Se mezclan igual las notas del examen (notas) y las de las minirrondas (internas): así la forma de alarmar de cada
ronda se elige con notas de prueba de la propia mezcla, sin mirar el examen.
"""

import pandas as pd

PESO_RED = 0.5

CLAVES_EXAMEN = ['esquema', 'patient', 'ronda', 'id_clip']
CLAVES_INTERNAS = ['esquema', 'patient', 'ronda', 'pliegue_interno', 'pieza', 't_s']


def mezclar(notas_xgb, notas_red, claves, peso_red=PESO_RED):
    """Las filas de XGBoost con la nota mezclada; guarda también nota_xgb y nota_red.

    Exige que los dos modelos tengan exactamente las mismas filas (mismas rondas y minutos): si no, error.
    """
    for nombre, d in [('XGBoost', notas_xgb), ('red', notas_red)]:
        assert not d.duplicated(claves).any(), f'Filas repetidas en las notas de {nombre}.'
    assert len(notas_xgb) == len(notas_red), f'Distinto número de filas: XGBoost {len(notas_xgb)}, red {len(notas_red)}.'
    base = notas_xgb.drop(columns=[c for c in ['nota_sd'] if c in notas_xgb]).rename(columns={'nota': 'nota_xgb'})
    juntas = base.merge(notas_red[claves + ['nota']].rename(columns={'nota': 'nota_red'}), on=claves, how='inner',
                        validate='one_to_one')
    assert len(juntas) == len(notas_xgb), f'{len(notas_xgb) - len(juntas)} filas sin pareja entre los dos modelos.'
    juntas['nota'] = (1 - peso_red) * juntas.nota_xgb + peso_red * juntas.nota_red
    return juntas


def correlacion_ninos(juntas):
    """Correlación (Spearman) entre las notas de los dos modelos, por niño: cuanto más baja, más se complementan."""
    return pd.Series({p: d.nota_xgb.corr(d.nota_red, method='spearman') for p, d in juntas.groupby('patient')},
                     name='correlacion').rename_axis('patient')
