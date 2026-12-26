"""El XGBoost con las medidas nuevas (F04.18.TUSZ).

Motivo para cambiar: que cambie cómo se entrena o se puntúa con ellas.

Mismas filas, mismos pesos, misma calma y mismos ajustes que el elegido en F04.17.TUSZ. Solo se añaden COLUMNAS.
"""

import numpy as np
import pandas as pd

from tfm_comun.deteccion.calma.medidas import leer_paciente
from tfm_comun.deteccion.conjuntos import conjunto
from tfm_comun.deteccion.modelo_general import entrenar, etiquetas, puntuar
from tfm_comun.deteccion.recorte import matriz_entreno
from tfm_comun.deteccion.ritmo.recorrer import leer_ritmo, medidas_continuo


def entrenar_pliegue(reparto, k, base, nuevas, calma, m_calma, x_calma, fraccion):
    """(modelo, info) del pliegue k. base: como en F04.17.TUSZ. nuevas: {'posicion': Serie id_clip -> fila, 'x': medidas nuevas}."""
    entreno, _ = conjunto(reparto, f'pliegue_{k}')
    m, _ = matriz_entreno(entreno, base['medidas'], base['posicion'], base['ruta_clips'], base['normalizacion'], base['recortadas'])
    peso, usa = entreno.peso.to_numpy(float), (calma.pliegue != k).to_numpy()
    c = calma[usa]
    peso_calma = (1 / c.groupby('patient').patient.transform('size').to_numpy(float)
                  * peso.sum() * fraccion / (1 - fraccion) / c.patient.nunique())                  # igual que en F04.17.TUSZ
    x = np.concatenate([np.concatenate([m, nuevas['x'][nuevas['posicion'].loc[entreno.id_clip].to_numpy()]], axis=1),
                        np.concatenate([m_calma[usa], x_calma[usa]], axis=1)])
    modelo = entrenar(x, np.concatenate([etiquetas(entreno), np.zeros(len(c), int)]), np.concatenate([peso, peso_calma]), base['ajustes'])
    return modelo, {'pliegue': k, 'clips': len(x), 'medidas': x.shape[1], 'clips de calma': len(c),
                    'comparte pacientes': len(set(c.patient) & set(entreno.patient))}


def puntuar_todo(modelos, carpeta_medidas, carpeta_ritmo, pliegue_de, progreso=None):
    """La nota de cada clip del EEG: file, clip_desde_s y nota. modelos: {pliegue: modelo}."""
    partes, pacientes = [], sorted(pliegue_de.index)
    for p in (pacientes if progreso is None else progreso(pacientes, desc='poner nota', leave=False)):
        t, m = leer_paciente(carpeta_medidas, p)
        if len(t):
            x = np.concatenate([m, medidas_continuo(t, m, leer_ritmo(carpeta_ritmo, p))], axis=1)
            partes.append(t[['file', 'clip_desde_s']].assign(nota=np.round(puntuar(modelos[int(pliegue_de[p])], x), 5)))
    return pd.concat(partes, ignore_index=True)


def peso_por_familia(modelos, familias):
    """Qué parte de la ganancia de XGBoost se lleva cada familia de medidas (media de los pliegues). familias: {nombre: cuántas columnas}."""
    from tfm_comun.prediccion.modelos.xgboost_arboles import pesos_explicativos
    g = np.mean([pesos_explicativos(m) for m in modelos.values()], axis=0)
    cortes = np.cumsum([0, *familias.values()])
    return pd.DataFrame({'medidas': familias, 'parte de la ganancia (%)': {n: 100 * g[a:b].sum() for n, a, b in zip(familias, cortes, cortes[1:])}})
