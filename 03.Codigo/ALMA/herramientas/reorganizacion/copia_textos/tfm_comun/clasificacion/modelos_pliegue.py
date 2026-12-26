"""Los modelos de cada pliegue del modelo de clasificación (mezcla_3: XGBoost + red), para poner nota a clips NUEVOS.

Motivo para cambiar: que cambie cómo se recuperan, se guardan o se usan los modelos de los pliegues.

En sencillo: la validación cruzada (F04.05.TUSZ) entrenó 5 veces el clasificador, una por pliegue, pero solo guardó las
NOTAS que puso. Para clasificar clips que no estaban entonces (los del detector en F04.07 y los de 🟢 eval en F04.08) hace
falta tener los 5 modelos a mano:
    - XGBoost: no se guarda. Es determinista (semilla 42): se vuelve a entrenar igual, con las mismas crisis y pesos.
    - La red (3 semillas por pliegue): se vuelve a entrenar con la MISMA receta (misma huella que F04.05) y sus pesos se
      guardan en disco (redes_pliegue_<k>.pt). La siguiente vez se leen.
Para usarlos hay dos formas:
    - 'propio': cada crisis la puntúa el modelo del pliegue que NO vio a su paciente (validación cruzada, 🟡 dev).
    - 'todos':  la puntúan los 5 modelos y se hace la media (🟢 eval: ningún modelo vio a esos pacientes).
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch

from tfm_comun.clasificacion.clases import clases_presentes
from tfm_comun.clasificacion.entreno_red import datos_en_memoria, probabilidades
from tfm_comun.clasificacion.mezcla import mezclar
from tfm_comun.clasificacion.modelos import crear, entradas, etiquetas
from tfm_comun.clasificacion.pesos import pesos_por_clase
from tfm_comun.clasificacion.red import RedDCRNNClasificacion
from tfm_comun.clasificacion.validacion import COLUMNAS_NOTA
from tfm_comun.clasificacion.validacion_red import huella_pliegue, redes_pliegue


@dataclass
class ModeloPliegue:
    """Lo que aprendió el clasificador en un pliegue: XGBoost, las redes (una por semilla) y su normalización."""
    pliegue: int
    clases: list
    xgboost: object
    redes: list
    globales: tuple                     # (media, desviación) del entrenamiento del pliegue, para normalizar los clips
    pacientes_entreno: set = field(default_factory=set)
    red_leida: bool = False             # True = la red se leyó de disco; False = se entrenó ahora


# ---- XGBoost --------------------------------------------------------------------------------------------------

def xgboost_pliegue(crisis, medidas, k, ajustes):
    """El XGBoost del pliegue k, entrenado EXACTAMENTE como en validacion.validacion_cruzada() (mismas filas y pesos)."""
    crisis = crisis.reset_index(drop=True)
    x, y = entradas('xgboost_medidas', crisis, medidas), etiquetas(crisis)
    examen = (crisis.pliegue == k).to_numpy()
    entreno = crisis[~examen]
    pesos = pesos_por_clase(entreno)
    modelo = crear('xgboost_medidas', ajustes)
    modelo.fit(x[~examen], y[~examen], sample_weight=entreno.clase_tang.map(pesos).to_numpy())
    return modelo


# ---- La red: guardar y leer ----------------------------------------------------------------------------------

def guardar_redes(ruta, codigo, redes, globales):
    """Guarda los pesos de las redes de un pliegue (en CPU) con su huella y su normalización."""
    ruta.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'huella': codigo,
                'estados': [{k: v.detach().cpu() for k, v in red.state_dict().items()} for red in redes],
                'media': torch.as_tensor(globales[0]), 'desviacion': torch.as_tensor(globales[1])}, ruta)


def leer_redes(ruta, codigo, arquitectura, dispositivo):
    """(redes, globales) guardadas con esa huella, o None si no están o son de otra receta."""
    if not ruta.exists():
        return None
    guardado = torch.load(ruta, map_location='cpu', weights_only=True)
    if guardado.get('huella') != codigo:
        return None
    redes = []
    for estado in guardado['estados']:
        red = RedDCRNNClasificacion(**arquitectura).to(dispositivo)
        red.load_state_dict(estado)
        red.eval()
        redes.append(red)
    return redes, (guardado['media'].numpy(), guardado['desviacion'].numpy())


# ---- Los 5 pliegues -------------------------------------------------------------------------------------------

def modelos_pliegue(crisis, medidas, lfft, ajustes_xgb, nombre_red, receta, arquitectura, ajustes_red, semillas,
                    fraccion, dispositivo, carpeta, base_huella, codificador=None, reentrenar=False, progreso=None):
    """Los modelos de los 5 pliegues: {pliegue: ModeloPliegue}, y una tabla de qué se leyó y qué se entrenó.

    Parámetros (los mismos que en F04.05.TUSZ, para que la huella de la red sea la misma):
        crisis: las de 🔵 train + 🟡 dev con 3 clases y su pliegue. medidas, lfft: sus 160 medidas y sus clips.
        ajustes_xgb: AJUSTES_XGBOOST_CLASIFICACION. nombre_red: NOMBRE_RED_3. receta, arquitectura, ajustes_red,
        semillas, fraccion: los de la red. carpeta: dónde se guardan las redes. base_huella: la de F04.05.TUSZ.
        codificador: el preentreno (si la receta lo usa). reentrenar: True = entrenar aunque estén guardadas.
    """
    crisis = crisis.reset_index(drop=True)
    clases = clases_presentes(crisis.clase_tang)
    modelos, filas = {}, []
    pliegues = sorted(int(k) for k in crisis.pliegue.unique())
    for k in (pliegues if progreso is None else progreso(pliegues, desc='pliegues')):
        codigo = huella_pliegue(crisis, k, nombre_red, receta, arquitectura, ajustes_red, semillas, fraccion, base_huella)
        ruta = carpeta / f'redes_pliegue_{k}.pt'
        leidas = None if reentrenar else leer_redes(ruta, codigo, arquitectura, dispositivo)
        if leidas is None:
            redes, globales, _ = redes_pliegue(crisis, lfft, k, receta, arquitectura, ajustes_red, semillas, fraccion,
                                               dispositivo, codificador)
            guardar_redes(ruta, codigo, redes, globales)
        else:
            redes, globales = leidas
        examen = (crisis.pliegue == k).to_numpy()
        modelos[k] = ModeloPliegue(pliegue=k, clases=clases, xgboost=xgboost_pliegue(crisis, medidas, k, ajustes_xgb),
                                   redes=redes, globales=globales, pacientes_entreno=set(crisis.patient[~examen]),
                                   red_leida=leidas is not None)
        filas.append({'pliegue': k, 'crisis que aprenden': int((~examen).sum()), 'crisis del pliegue': int(examen.sum()),
                      'redes': len(redes), 'red': 'leída de disco' if leidas is not None else 'entrenada ahora',
                      'huella': codigo})
    return modelos, pd.DataFrame(filas).set_index('pliegue')


# ---- Poner nota a clips ---------------------------------------------------------------------------------------

def _prob_red(modelo, lfft, segundos, dispositivo, segundos_max=None):
    """Probabilidades de la red de un pliegue (media de sus semillas) para unos clips: (n, clases)."""
    filas = pd.DataFrame({'segundos_validos': np.asarray(segundos, dtype=float), 'clase_tang': 'CF', 'peso_clase': 1.0,
                          'patient': 'x'})          # la clase no se usa al puntuar: solo hace falta para montar los datos
    datos = datos_en_memoria(lfft, filas, dispositivo, modelo.globales, segundos_max)
    return np.mean([probabilidades(red, datos, np.arange(len(filas))) for red in modelo.redes], axis=0)


def _prob_xgb(modelo, medidas):
    return modelo.xgboost.predict_proba(np.asarray(medidas, dtype=np.float32))


def tabla_notas(filas, probabilidad, clases, nombre):
    """Las notas en el formato de siempre (COLUMNAS_NOTA, prob_<clase>, prediccion, acierto)."""
    notas = filas.assign(modelo=nombre).reset_index(drop=True)[COLUMNAS_NOTA].copy()
    for i, c in enumerate(clases):
        notas[f'prob_{c}'] = probabilidad[:, i]
    notas['prediccion'] = np.array(clases)[probabilidad.argmax(axis=1)]
    notas['acierto'] = notas.prediccion == notas.clase_tang
    return notas


def puntuar(modelos, filas, medidas, lfft, dispositivo, como, nombres, peso_red=0.5, segundos_max=None):
    """Notas de XGBoost, de la red y de su mezcla para unos clips.

    Parámetros:
        modelos: modelos_pliegue(). filas: una fila por clip con las columnas de COLUMNAS_NOTA (y 'pliegue' si como =
            'propio'). medidas, lfft: sus 160 medidas y sus clips, en el mismo orden. como: 'propio' o 'todos' (arriba).
        nombres: (nombre de XGBoost, de la red, de la mezcla), p. ej. (NOMBRE_XGB_3, NOMBRE_RED_3, NOMBRE_MEZCLA_3).
        peso_red: el de la mezcla (PESO_RED_MEZCLA_CLASIFICACION). segundos_max: el de la receta de la red.
    Devuelve: {nombre: notas} para los tres modelos.
    """
    filas = filas.reset_index(drop=True)
    clases = next(iter(modelos.values())).clases
    segundos = filas.segundos_validos.to_numpy(float)
    p_xgb = np.full((len(filas), len(clases)), np.nan, dtype=np.float32)
    p_red = np.full_like(p_xgb, np.nan)
    if como == 'propio':
        for k, modelo in modelos.items():
            sel = (filas.pliegue == k).to_numpy()
            if sel.any():
                p_xgb[sel] = _prob_xgb(modelo, medidas[sel])
                p_red[sel] = _prob_red(modelo, lfft[sel], segundos[sel], dispositivo, segundos_max)
    elif como == 'todos':
        p_xgb[:] = np.mean([_prob_xgb(m, medidas) for m in modelos.values()], axis=0)
        p_red[:] = np.mean([_prob_red(m, lfft, segundos, dispositivo, segundos_max) for m in modelos.values()], axis=0)
    else:
        raise ValueError(f"como = {como!r}: tiene que ser 'propio' o 'todos'.")
    assert np.isfinite(p_xgb).all() and np.isfinite(p_red).all(), 'Hay clips sin nota (¿alguno sin pliegue?).'
    nombre_xgb, nombre_red, nombre_mezcla = nombres
    notas_xgb, notas_red = tabla_notas(filas, p_xgb, clases, nombre_xgb), tabla_notas(filas, p_red, clases, nombre_red)
    return {nombre_xgb: notas_xgb, nombre_red: notas_red,
            nombre_mezcla: mezclar(notas_xgb, notas_red, peso_red, nombre_mezcla)}


def comparar_con_guardadas(nuevas, guardadas):
    """Cuánto se parecen unas notas recalculadas a las que guardó su notebook (mismas crisis).

    Devuelve: (diferencia máxima de probabilidad, parte de crisis con la misma clase elegida).
    """
    columnas = [c for c in nuevas.columns if c.startswith('prob_')]
    a = nuevas.set_index('crisis_id').sort_index()
    b = guardadas.set_index('crisis_id').loc[a.index]
    return float(np.abs(a[columnas].to_numpy() - b[columnas].to_numpy()).max()), float((a.prediccion == b.prediccion).mean())
