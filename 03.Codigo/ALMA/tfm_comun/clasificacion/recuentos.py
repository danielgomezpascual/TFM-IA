"""Recuentos de la clasificación: crisis y pacientes por clase, partición y pliegue.

Motivo para cambiar: que cambie qué se cuenta para decidir si una clase se puede medir.
"""

import pandas as pd

from tfm_comun.clasificacion.parametros import CLASES_TANG

SPLITS = ['train', 'dev', 'eval']


def por_clase_y_particion(crisis, columna='clase_tang', orden=CLASES_TANG):
    """Crisis y pacientes por clase (filas) y partición (columnas agrupadas: train | dev | eval)."""
    g = crisis.groupby([columna, 'split']).agg(crisis=('crisis_id', 'size'), pacientes=('patient', 'nunique'))
    tabla = g.unstack('split').fillna(0).astype(int).swaplevel(axis=1)
    columnas = [(s, m) for s in SPLITS for m in ['crisis', 'pacientes'] if (s, m) in tabla.columns]
    return tabla.reindex(index=[c for c in orden if c in tabla.index], columns=pd.MultiIndex.from_tuples(columnas))


def por_clase_y_pliegue(crisis, que='crisis'):
    """Crisis (o pacientes) de 🔵 train + 🟡 dev por clase y pliegue."""
    td = crisis[crisis.pliegue.notna()]
    valor = 'size' if que == 'crisis' else 'nunique'
    tabla = td.pivot_table(index='clase_tang', columns='pliegue', values='patient', aggfunc=valor, fill_value=0)
    tabla.columns = [f'pliegue {int(p)}' for p in tabla.columns]
    return tabla.reindex(CLASES_TANG).fillna(0).astype(int)


def pacientes_varias_clases(crisis):
    """Pacientes con crisis de más de una clase: cuáles y cuántas crisis de cada una."""
    tabla = pd.crosstab(crisis.patient, crisis.clase_tang).reindex(columns=CLASES_TANG, fill_value=0)
    varias = tabla[(tabla > 0).sum(axis=1) > 1]
    split = crisis.drop_duplicates('patient').set_index('patient').split
    return varias.assign(split=split.reindex(varias.index)).sort_values(CLASES_TANG, ascending=False)


def concentracion(crisis):
    """Por clase (🔵 train + 🟡 dev): pacientes, crisis y qué parte aporta el paciente con más crisis."""
    td = crisis[crisis.pliegue.notna()]
    filas = []
    for clase, g in td.groupby('clase_tang'):
        por_paciente = g.patient.value_counts()
        filas.append({'clase_tang': clase, 'pacientes': len(por_paciente), 'crisis': len(g),
                      'paciente con más crisis': por_paciente.index[0], 'sus crisis': int(por_paciente.iloc[0]),
                      'parte del total': por_paciente.iloc[0] / len(g)})
    return pd.DataFrame(filas).set_index('clase_tang').reindex(CLASES_TANG)


def duracion_y_relleno(crisis):
    """Por clase: duración de las crisis (mediana y cuartiles) y cuántas no llenan los 12 s del clip."""
    g = crisis.groupby('clase_tang')
    tabla = pd.DataFrame({
        'crisis': g.size(),
        'duración p25 (s)': g.duracion_s.quantile(0.25),
        'duración mediana (s)': g.duracion_s.median(),
        'duración p75 (s)': g.duracion_s.quantile(0.75),
        'clips con relleno': g.apply(lambda x: int((x.segundos_validos < 12).sum())),
    })
    tabla['% con relleno'] = 100 * tabla['clips con relleno'] / tabla.crisis
    return tabla.reindex(CLASES_TANG)
