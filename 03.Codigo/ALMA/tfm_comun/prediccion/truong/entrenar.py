"""
Entrenar la red de Truong en cada ronda de un niño y poner nota a su examen, guardando cada niño al terminar.

Motivo para cambiar: que cambie cómo aprende la red o cómo se guardan los avances.

Como él: las dos clases a partes iguales; el último 25 % de cada una (en el tiempo) no se estudia y decide cuándo parar; se queda la
red de la mejor época (la de menor error de estudio + error de validación).
"""

import copy
import hashlib
import json

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from tfm_comun.prediccion.truong import parametros as P
from tfm_comun.prediccion.truong.red import RedTruong
from tfm_comun.red.reproducibilidad import fijar_semillas


def igualar(filas_a, filas_b):
    """Las dos listas con el mismo número de ventanas: de la larga se coge una de cada k, repartidas en el tiempo."""
    n = min(len(filas_a), len(filas_b))
    return tuple(f[np.floor(np.arange(n) * len(f) / n).astype(int)] for f in (filas_a, filas_b))


def separar_validacion(filas, parte=P.PARTE_VALIDACION):
    """(para aprender, para decidir cuándo parar): el último trozo, en el orden del tiempo."""
    corte = int(len(filas) * (1 - parte))
    return filas[:corte], filas[corte:]


def _a_red(dibujos):
    return dibujos.float() * P.PASO_GUARDADO


def entrenar_una(dibujos, pre, calma, semilla, dispositivo):
    """Una red. dibujos: uint8 del niño. pre, calma: filas de estudio en el orden del tiempo. Devuelve (red, mejor época)."""
    fijar_semillas(semilla)
    pre, calma = igualar(pre, calma)
    (pa, pv), (ca, cv) = separar_validacion(pre), separar_validacion(calma)
    carga = lambda a, b: (torch.from_numpy(dibujos[np.concatenate([a, b])]).to(dispositivo),
                          torch.cat([torch.ones(len(a)), torch.zeros(len(b))]).long().to(dispositivo))
    (x, y), (xv, yv) = carga(pa, ca), carga(pv, cv)
    red = RedTruong(dibujos.shape[1], *dibujos.shape[2:]).to(dispositivo)
    optimizador = torch.optim.Adam(red.parameters(), lr=P.LR, eps=1e-8)
    mejor, mejor_epoca, estado = np.inf, 0, None
    for epoca in range(1, P.EPOCAS_MAX + 1):
        red.train()
        orden, suma = torch.randperm(len(x), device=dispositivo), 0.0
        for i in range(0, len(x), P.LOTE):
            k = orden[i:i + P.LOTE]
            perdida = F.cross_entropy(red(_a_red(x[k])), y[k])
            optimizador.zero_grad()
            perdida.backward()
            optimizador.step()
            suma += perdida.detach() * len(k)
        red.eval()
        with torch.no_grad():
            valida = sum(F.cross_entropy(red(_a_red(xv[i:i + P.LOTE_PUNTUAR])), yv[i:i + P.LOTE_PUNTUAR], reduction='sum')
                         for i in range(0, len(xv), P.LOTE_PUNTUAR)) / len(xv)
        error = float(suma) / len(x) + float(valida)
        if error < mejor:
            mejor, mejor_epoca, estado = error, epoca, copy.deepcopy(red.state_dict())
        elif epoca - mejor_epoca >= P.PACIENCIA:
            break
    red.load_state_dict(estado)
    red.eval()
    return red, mejor_epoca


@torch.no_grad()
def puntuar(red, dibujos, filas, dispositivo):
    """La nota de 0 a 1 de cada ventana (probabilidad de ⏳)."""
    return np.concatenate([torch.softmax(red(_a_red(torch.from_numpy(dibujos[filas[i:i + P.LOTE_PUNTUAR]]).to(dispositivo))), 1)[:, 1]
                           .cpu().numpy() for i in range(0, len(filas), P.LOTE_PUNTUAR)])


def rondas_de_nino(reparto_nino, ventanas, dibujos, con_solapadas, dispositivo, progreso=None):
    """Todas las rondas de un niño: (notas por ventana del examen, una fila por entrenamiento).

    reparto_nino: las filas de un niño (con 't_s'). ventanas: id_clip, mitad, retraso_s; la fila i es dibujos[i].
    """
    v = ventanas.reset_index(names='fila')
    notas, control = [], []
    grupos = list(reparto_nino.groupby('ronda'))
    for ronda, r in (grupos if progreso is None else progreso(grupos, desc='rondas', leave=False)):
        examen = r[(r.papel == 'examen') & r.usar][['id_clip', 'clase', 't_s']].merge(v[v.mitad >= 0], on='id_clip')
        estudio = r[r.entrenar & (r.peso_entreno > 0)][['id_clip', 'clase', 't_s']].drop_duplicates('id_clip').merge(v, on='id_clip')
        if not con_solapadas:
            estudio = estudio[estudio.mitad >= 0]
        estudio = estudio.assign(t=estudio.t_s + estudio.retraso_s).sort_values('t', kind='stable')
        pre = estudio.fila[estudio.clase == 'preictal'].to_numpy()
        calma = estudio.fila[(estudio.clase == 'interictal') & (estudio.mitad >= 0)].to_numpy()
        filas, nota = examen.fila.to_numpy(), 0.0
        for semilla in P.SEMILLAS:
            red, epoca = entrenar_una(dibujos, pre, calma, semilla, dispositivo)
            nota = nota + puntuar(red, dibujos, filas, dispositivo) / len(P.SEMILLAS)
            control.append({'ronda': ronda, 'semilla': semilla, 'ventanas_pre': len(pre), 'ventanas_calma': len(calma),
                            'aprende_por_clase': int(min(len(pre), len(calma)) * (1 - P.PARTE_VALIDACION)), 'mejor_epoca': epoca})
        notas.append(examen[['id_clip', 'mitad']].assign(ronda=ronda, nota=nota))
    return pd.concat(notas, ignore_index=True), pd.DataFrame(control)


def huella(reparto_nino, ventanas, canales, con_solapadas):
    """Un código que cambia si cambian los datos o los ajustes: lo guardado con otra huella no se usa."""
    r = reparto_nino[reparto_nino.usar | reparto_nino.entrenar]
    ajustes = {k: str(x) for k, x in vars(P).items() if k.isupper() and k not in ('MODELOS', 'MEDIDAS', 'CARPETA')}
    texto = json.dumps([ajustes, canales, bool(con_solapadas)], sort_keys=True)
    for tabla in (r[['ronda', 'papel', 'id_clip']].astype(str), ventanas[['id_clip', 'mitad', 'inicio_s']].astype(str)):
        texto += str(int(pd.util.hash_pandas_object(tabla, index=False).sum()))
    return hashlib.md5(texto.encode()).hexdigest()[:10]


def leer_hecho(carpeta, modelo, nino, codigo):
    """(notas, control) si ese niño ya está hecho con la misma huella; si no, None."""
    rutas = [carpeta / f'{modelo}_{nino}_{codigo}_{parte}.csv' for parte in ('notas', 'control')]
    return tuple(pd.read_csv(r) for r in rutas) if all(r.exists() for r in rutas) else None


def guardar_hecho(carpeta, modelo, nino, codigo, notas, control):
    """Guarda un niño (el control al final: un niño a medias nunca cuenta como hecho)."""
    carpeta.mkdir(parents=True, exist_ok=True)
    for parte, tabla in (('notas', notas), ('control', control)):
        ruta = carpeta / f'{modelo}_{nino}_{codigo}_{parte}.csv'
        tabla.to_csv(ruta.with_suffix('.tmp'), index=False)
        ruta.with_suffix('.tmp').replace(ruta)
