"""
(XGBoost) Un examen con la receta de un peldaño: qué medidas ve el modelo y si entrena con copias debilitadas.

Motivo para cambiar: que cambie cómo se monta el examen de un peldaño.

Es modelo_general.examen_completo() con dos añadidos opcionales (receta = un peldaño de parametros.ESCALONES):
    fondo   : a las 160 medidas se les pegan las 80 de la diferencia con lo normal (240 en total).
    debiles : se añaden al entrenamiento las copias debilitadas de 🟩 absz, 🟥 fnsz y 🟦 gnsz; original y copia
              se reparten el peso (fondo_paciente/debiles.py). Al examinar, nunca.
"""

import time

import numpy as np

from tfm_comun.deteccion.conjuntos import conjunto, pacientes_compartidos
from tfm_comun.deteccion.escalera.medidas import calcular_medidas_fondo, medidas_debiles
from tfm_comun.deteccion.modelo_general import entrenar, etiquetas, puntuar, tabla_notas
from tfm_comun.deteccion.parametros import SEMILLA_DETECCION
from tfm_comun.deteccion.recorte import matriz_entreno
from tfm_comun.fondo_paciente.debiles import con_copias_debilitadas


def _con_fondo(x, filas, medidas_fondo, posicion, ruta_clips, ruta_fondo, recortadas_fondo):
    """Pega a x las 80 medidas de la diferencia; las filas recortadas, con su versión recortada."""
    xf = np.asarray(medidas_fondo[posicion.loc[filas.id_clip].to_numpy()], dtype=np.float32).copy()
    corto = (filas.segundos < filas.segundos_validos - 1e-6).to_numpy()
    if corto.any():
        f = filas[corto]
        if recortadas_fondo is not None and f.id_clip.isin(recortadas_fondo.index).all():
            xf[corto] = recortadas_fondo.loc[f.id_clip].to_numpy(dtype=np.float32)
        else:
            xf[corto] = calcular_medidas_fondo(f, ruta_clips, ruta_fondo, segundos=f.segundos.to_numpy())
    return np.concatenate([x, xf], axis=1)


def examen_escalon(reparto, examen, receta, medidas, medidas_fondo, posicion, ruta_clips, ruta_fondo, normalizacion,
                   ajustes, recortadas=None, recortadas_fondo=None, con_pesos=True, semilla=SEMILLA_DETECCION):
    """Un examen entero con la receta de un peldaño. Devuelve (notas, modelo, info), como examen_completo().

    Parámetros (además de los de modelo_general.examen_completo):
        receta: {'fondo': bool, 'debiles': bool}. medidas_fondo: array (clips, 80) en el orden de `posicion`.
        ruta_fondo: carpeta fondo_clips/ de F02.05.TUSZ. recortadas_fondo: cache de tabla_fondo_recortadas().
    """
    inicio = time.perf_counter()
    entreno, examinar = conjunto(reparto, examen, con_pesos)
    x, recortes = matriz_entreno(entreno, medidas, posicion, ruta_clips, normalizacion, recortadas)
    examinar_e = examinar.assign(segundos=examinar.segundos_validos)
    xe = np.asarray(medidas[posicion.loc[examinar.id_clip].to_numpy()], dtype=np.float32)
    if receta['fondo']:
        x = _con_fondo(x, entreno, medidas_fondo, posicion, ruta_clips, ruta_fondo, recortadas_fondo)
        xe = _con_fondo(xe, examinar_e, medidas_fondo, posicion, ruta_clips, ruta_fondo, None)
    y, peso, copias = etiquetas(entreno), entreno.peso.to_numpy(), 0
    if receta['debiles']:
        con_copias = con_copias_debilitadas(entreno, semilla=semilla)
        nuevas = con_copias[con_copias.copia_debil]
        xc = medidas_debiles(nuevas, ruta_clips, ruta_fondo, normalizacion, receta['fondo'])
        x = np.concatenate([x, xc], axis=0)
        y = np.concatenate([y, etiquetas(nuevas)])
        peso = con_copias.peso.to_numpy()                   # originales primero (pesos a medias) y copias detrás
        copias = len(nuevas)
    modelo = entrenar(x, y, peso, ajustes, semilla)
    nota = puntuar(modelo, xe)
    info = {'examen': examen, 'splits_entreno': sorted(entreno.split.unique()),
            'clips_entreno': len(entreno), 'copias_debiles': copias, 'medidas': x.shape[1],
            'pacientes_entreno': entreno.patient.nunique(),
            'clips_examen': len(examinar), 'pacientes_examen': examinar.patient.nunique(),
            'recortadas': recortes, 'por_recortar': int((entreno.segundos < entreno.segundos_validos - 1e-6).sum()),
            'pacientes_compartidos': len(pacientes_compartidos(entreno, examinar)),
            'segundos': time.perf_counter() - inicio}
    return tabla_notas(examinar, nota, examen), modelo, info
