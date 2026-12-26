"""La receta nueva de las redes: que cada una decida cuándo parar con pacientes distintos (F05.29.TUSZ).

Motivo para cambiar: que cambie cómo se reparte la validación, qué pesa cada paciente o cómo se guardan las redes.

La red es la de siempre (DCRNN de red.py, mismo preentreno, mismos ajustes). Cambia CÓMO aprende:
                        receta de ahora (validacion_red.py)            receta nueva
    qué distingue       los tres tipos                                 solo focal o generalizada
    cuándo parar        con ~16 pacientes, LOS MISMOS en todas las     por rotación: los pacientes se parten en 5 grupos y
                        redes del pliegue                              cada red usa uno distinto. Todos validan una vez
    qué pesa validar    cada crisis (y mucho las pocas ausencias)      cada paciente igual
    qué pesa aprender   cada crisis igual                              a medio camino entre crisis y paciente
                                                                       (receta_xgboost.pesos): si todos los pacientes pesaran
                                                                       igual, se aprendería de memoria a los de una crisis
Las dos recetas usan el mismo número de redes por pliegue (N_REDES), para que la comparación sea justa.
"""

import numpy as np
import pandas as pd
import torch

from tfm_comun.clasificacion.entreno_red import datos_en_memoria, entrenar, probabilidades
from tfm_comun.clasificacion.receta_xgboost import pesos
from tfm_comun.clasificacion.red import RedDCRNNClasificacion, crear_red
from tfm_comun.clasificacion.regla_mejora import CLASES_QUE_DECIDEN
from tfm_comun.clasificacion.validacion_red import apartar_validacion, huella, redes_pliegue
from tfm_comun.red.clips.normalizar import estadisticos_globales

N_REDES = 5
PESO_APRENDER, PESO_VALIDAR = 'a medio camino', 'cada paciente igual'


# ── La validación por rotación ───────────────────────────────────────────────────────────────────────────────────────
def repartir_validacion(clips, partes, semilla):
    """{paciente: grupo de 0 a partes-1}. Cada grupo lleva parecidos pacientes con generalizadas y pacientes con muchas crisis."""
    rng = np.random.default_rng(semilla)
    t = clips.groupby('patient').agg(crisis=('patient', 'size'), con_gn=('clase_tang', lambda c: (c == 'GN').any())).reset_index()
    t['azar'] = rng.random(len(t))
    grupo = {}
    for _, g in t.sort_values(['crisis', 'azar'], ascending=[False, True]).groupby('con_gn'):
        for i in range(0, len(g), partes):                                        # de mayor a menor, uno para cada grupo
            tanda = g.patient.iloc[i:i + partes]
            grupo.update(zip(tanda, rng.permutation(partes)[:len(tanda)].tolist()))
    return grupo


# ── Las dos recetas, para un pliegue ─────────────────────────────────────────────────────────────────────────────────
def redes_nuevas(clips, lfft, k, arquitectura, ajustes, codificador, dispositivo, n_redes):
    """(redes, globales, historial) del pliegue k con la receta nueva."""
    sirve = (clips.clase_tang.isin(CLASES_QUE_DECIDEN) & (clips.pliegue != k)).to_numpy()
    entreno, x = clips[sirve].reset_index(drop=True), lfft[sirve]
    globales = estadisticos_globales(x)
    datos = datos_en_memoria(x, entreno.assign(peso_clase=1.0), dispositivo, globales)
    grupo = entreno.patient.map(repartir_validacion(entreno, n_redes, semilla=k)).to_numpy()
    redes, historiales = [], []
    for j in range(n_redes):
        valida = grupo == j
        w = np.zeros(len(entreno), np.float32)
        w[valida], w[~valida] = pesos(entreno[valida], PESO_VALIDAR), pesos(entreno[~valida], PESO_APRENDER)
        datos.w = torch.as_tensor(w, device=datos.dispositivo)
        red = crear_red({**arquitectura, 'n_clases': 2}, j, dispositivo, codificador)
        red, historial = entrenar(red, datos, np.flatnonzero(~valida), np.flatnonzero(valida), ajustes, j)
        redes.append(red)
        historiales.append(historial.assign(pliegue=int(k), semilla=j, pacientes_valida=int(entreno.patient[valida].nunique())))
    return redes, globales, pd.concat(historiales, ignore_index=True)


def redes_de_ahora(clips, lfft, k, arquitectura, ajustes, codificador, dispositivo, n_redes, fraccion):
    """(redes, globales, historial) del pliegue k con la receta de siempre (la misma función que F05.08.TUSZ)."""
    return redes_pliegue(clips, lfft, k, {'preentreno': True, 'segundos_max': None}, arquitectura, ajustes, range(n_redes), fraccion, dispositivo, codificador)


def pacientes_que_validan(clips, fraccion, n_redes):
    """Por pliegue, cuántos pacientes distintos (con focales o generalizadas) deciden cuándo parar con cada receta."""
    filas = {}
    for k in sorted(int(v) for v in clips.pliegue.unique()):
        entreno = clips[clips.pliegue != k].reset_index(drop=True)
        ahora = entreno.patient[apartar_validacion(entreno, fraccion, semilla=k)].nunique()
        filas[k] = {'aprenden': entreno.patient.nunique(), 'validan · receta de ahora': ahora,
                    'validan · receta nueva': len(repartir_validacion(entreno[entreno.clase_tang.isin(CLASES_QUE_DECIDEN)], n_redes, semilla=k))}
    return pd.DataFrame(filas).T


# ── Los cinco pliegues, guardando cada uno al acabar ─────────────────────────────────────────────────────────────────
def redes_de_los_pliegues(nombre, hacer, clips, arquitectura, dispositivo, carpeta, marca, reentrenar=False, progreso=lambda x, **q: x):
    """({pliegue: (redes, globales)}, historial, leídos de disco). Si se corta, al volver a ejecutar sigue por donde iba.

    hacer: función pliegue -> (redes, globales, historial). marca: lo que define la receta (si cambia, se entrena otra vez).
    """
    carpeta.mkdir(parents=True, exist_ok=True)
    resultado, historiales, leidos = {}, [], 0
    for k in progreso(sorted(int(v) for v in clips.pliegue.unique()), desc=nombre):
        codigo, ruta = huella(nombre, marca, k, sorted(clips.crisis_id)), carpeta / f'{nombre}_pliegue_{k}.pt'
        guardado = torch.load(ruta, map_location='cpu', weights_only=True) if ruta.exists() and not reentrenar else {}
        if guardado.get('huella') == codigo:
            redes = []
            for estado in guardado['estados']:
                red = RedDCRNNClasificacion(**arquitectura).to(dispositivo)
                red.load_state_dict(estado)
                redes.append(red.eval())
            globales, historial, leidos = (guardado['media'].numpy(), guardado['desviacion'].numpy()), pd.DataFrame(guardado['historial']), leidos + 1
        else:
            redes, globales, historial = hacer(k)
            torch.save({'huella': codigo, 'estados': [{n: v.detach().cpu() for n, v in red.state_dict().items()} for red in redes],
                        'media': torch.as_tensor(globales[0]), 'desviacion': torch.as_tensor(globales[1]),
                        'historial': [{n: (v.item() if hasattr(v, 'item') else v) for n, v in f.items()} for f in historial.to_dict('records')]}, ruta)
        resultado[k] = (redes, globales)
        historiales.append(historial)
    return resultado, pd.concat(historiales, ignore_index=True), leidos


def examinar(redes, clips, lfft, dispositivo):
    """(clips, clases): la probabilidad de cada clase, media de las redes del pliegue que NO vio al paciente. Solo mira el EEG."""
    p = None
    for k, (las_redes, globales) in redes.items():
        suyos = (clips.pliegue == k).to_numpy()
        datos = datos_en_memoria(lfft[suyos], clips[suyos].assign(peso_clase=1.0).reset_index(drop=True), dispositivo, globales)
        q = np.mean([probabilidades(red, datos, np.arange(int(suyos.sum()))) for red in las_redes], axis=0)
        p = np.full((len(clips), q.shape[1]), np.nan, np.float32) if p is None else p
        p[suyos] = q
    return p
