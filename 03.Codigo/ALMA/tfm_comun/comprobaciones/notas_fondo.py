"""
La nota del detector antiguo en el 💤 de cada montaje: ¿le parece crisis el fondo de un equipo más que el de otro?

Motivo para cambiar: que cambie cómo se resume la nota por paciente o por montaje.

En sencillo: si el detector da notas altas al EEG SIN crisis de un equipo concreto, ha aprendido algo de ese equipo.
Se resume primero por paciente (cada paciente cuenta una vez) y luego por montaje.
"""

import pandas as pd


def por_paciente(notas, columnas, umbral):
    """Por montaje y paciente: clips, nota mediana y % de clips por encima del umbral, de cada modelo."""
    filas = []
    for (montaje, paciente), g in notas.groupby(['montage', 'patient']):
        fila = {'montage': montaje, 'patient': paciente, 'clips': len(g), 'horas': g.segundos_validos.sum() / 3600}
        for c in columnas:
            fila[f'{c} · mediana'] = g[c].median()
            fila[f'{c} · % > {umbral}'] = 100 * (g[c] > umbral).mean()
        filas.append(fila)
    return pd.DataFrame(filas)


def por_montaje(tabla_pacientes, columnas, umbral):
    """Por montaje: pacientes, horas y la MEDIANA ENTRE PACIENTES del % de clips por encima del umbral."""
    agregados = {'pacientes': ('patient', 'size'), 'horas': ('horas', 'sum')}
    for c in columnas:
        agregados[f'{c} · % > {umbral}'] = (f'{c} · % > {umbral}', 'median')
    return tabla_pacientes.groupby('montage').agg(**agregados)
