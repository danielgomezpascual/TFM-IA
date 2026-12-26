"""
Entrenar CG-MambaNet: la red general (con otros niños), el ajuste a cada niño y las notas.

Motivo para cambiar: que cambie cómo aprende la red.
"""

import copy
import hashlib
import json
import math
import time

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from tfm_comun.prediccion.cg_mambanet import parametros as P
from tfm_comun.prediccion.cg_mambanet.datos import Ventanas, igualar, por_minuto, ventanas
from tfm_comun.prediccion.cg_mambanet.red import crear
from tfm_comun.prediccion.chuleta import auc
from tfm_comun.red.reproducibilidad import fijar_semillas


def persona(nino):
    return P.MISMA_PERSONA.get(nino, nino)


def quien_estudia(nino, ninos):
    """(estudian, validan): los niños con los que aprende la red de `nino` y los que avisan de cuándo parar. Ni él ni su misma persona están."""
    personas = sorted({persona(n) for n in ninos})
    i = personas.index(persona(nino))
    validan = {personas[(i + k) % len(personas)] for k in range(1, P.PERSONAS_VALIDACION + 1)}
    return [n for n in ninos if persona(n) not in validan | {persona(nino)}], [n for n in ninos if persona(n) in validan]


def codigo(minutos, *mas):
    """Un código que cambia si cambian los minutos, la red o los ajustes: lo guardado con otro código no se usa."""
    ajustes = [P.TAMANO, P.TAMANOS[P.TAMANO], P.GENERAL, P.AJUSTE, P.LOTE, P.PERSONAS_VALIDACION, P.TOPE_UV, P.FS_HZ, *mas]
    return hashlib.md5((json.dumps(ajustes, default=str) + '|'.join(sorted(minutos.id_clip))).encode()).hexdigest()[:10]


def _precision(dispositivo):
    tipo = torch.bfloat16 if dispositivo.type == 'cuda' and torch.cuda.is_bf16_supported() else torch.float32
    return torch.autocast(dispositivo.type, dtype=tipo, enabled=tipo != torch.float32)


def un_paso(red, datos, posiciones, optimizador):
    x, y = datos.lote(posiciones)
    with _precision(datos.dispositivo):
        salida = red(x)
    perdida = F.binary_cross_entropy_with_logits(salida.float(), y)            # las clases ya van igualadas: no hace falta darles peso
    optimizador.zero_grad(set_to_none=True)
    perdida.backward()
    torch.nn.utils.clip_grad_norm_(red.parameters(), 1.0)
    optimizador.step()
    return float(perdida.detach())


def _lotes(n, azar):
    orden = azar.permutation(n)
    lotes = [orden[i:i + P.LOTE] for i in range(0, n, P.LOTE)]
    return [t for t in lotes if len(t) > 1]                                    # BatchNorm necesita dos o más


@torch.no_grad()
def puntuar(red, datos):
    """La nota de 0 a 1 de cada ventana."""
    red.eval()
    notas = []
    for i in range(0, len(datos), 2 * P.LOTE):
        with _precision(datos.dispositivo):
            notas.append(torch.sigmoid(red(datos.lote(np.arange(i, min(i + 2 * P.LOTE, len(datos))))[0]).float()).cpu().numpy())
    return np.concatenate(notas)


def _auc_media(datos, notas):
    es = (datos.v.clase == 'preictal').to_numpy()
    return float(np.nanmean([auc(notas[i], es[i]) for i in datos.v.groupby('patient').indices.values()]))


def medir_tiempo(dispositivo, pasos=6):
    """Segundos por lote de cada tamaño de red, con ruido: para saber cuánto va a tardar antes de empezar."""
    filas = {}
    for tamano in P.TAMANOS:
        try:
            red = crear(tamano).to(dispositivo).train()
            opt = torch.optim.AdamW(red.parameters(), lr=1e-4)
            x, y = torch.randn(P.LOTE, P.CANALES, P.TROZOS * P.FS_HZ, device=dispositivo), torch.randint(0, 2, (P.LOTE,), device=dispositivo).float()
            for i in range(pasos):
                if i == 2:
                    inicio = time.perf_counter()                               # los dos primeros no cuentan: la tarjeta está arrancando
                with _precision(dispositivo):
                    perdida = F.binary_cross_entropy_with_logits(red(x).float(), y)
                opt.zero_grad(set_to_none=True)
                perdida.backward()
                opt.step()
                float(perdida.detach())
            filas[tamano] = {'parámetros': sum(p.numel() for p in red.parameters()), 'segundos por lote': (time.perf_counter() - inicio) / (pasos - 2), 'cabe': True}
        except torch.OutOfMemoryError:
            filas[tamano] = {'parámetros': sum(p.numel() for p in crear(tamano).parameters()), 'segundos por lote': float('nan'), 'cabe': False}
        red = opt = x = y = perdida = None
        if dispositivo.type == 'cuda':
            torch.cuda.empty_cache()
    return pd.DataFrame(filas).T


def entrenar_general(nino, minutos, senales, dispositivo, semilla, progreso=None):
    """La red general de un niño: aprende con los demás. Devuelve (estado, historia de cada época). La mejor época la eligen los de validación."""
    fijar_semillas(semilla)
    azar = np.random.default_rng(semilla)
    estudian, validan = quien_estudia(nino, sorted(minutos.patient.unique()))
    v = ventanas(minutos)
    datos = Ventanas(igualar(v[v.patient.isin(estudian)], azar), senales, dispositivo, quitar_picos=True)
    val = Ventanas(igualar(v[v.patient.isin(validan)], azar), senales, dispositivo, datos.media, datos.desviacion)
    red, a = crear().to(dispositivo), P.GENERAL
    optimizador = torch.optim.AdamW(red.parameters(), lr=a['lr'], weight_decay=a['weight_decay'])
    ritmo = torch.optim.lr_scheduler.LambdaLR(optimizador, lambda e: (e + 1) / a['calentar'] if e < a['calentar'] else 0.5 * (1 + math.cos(math.pi * (e - a['calentar']) / max(1, a['epocas_max'] - a['calentar']))))
    mejor, estado, historia = -1.0, None, []
    epocas = range(a['epocas_max'])
    for epoca in (epocas if progreso is None else (barra := progreso(epocas, desc=f'{nino}: épocas', leave=False))):
        inicio = time.perf_counter()
        red.train()
        perdida = np.mean([un_paso(red, datos, p, optimizador) for p in _lotes(len(datos), azar)])
        ritmo.step()
        nota = _auc_media(val, puntuar(red, val))
        historia.append({'epoca': epoca, 'perdida': perdida, 'auc_validacion': nota, 'segundos': time.perf_counter() - inicio, 'ventanas': len(datos)})
        if progreso is not None:
            barra.set_postfix_str(f'AUC en validación {nota:.3f}')
        if nota > mejor:
            mejor, estado, mejor_epoca = nota, copy.deepcopy({k: t.cpu() for k, t in red.state_dict().items()}), epoca
        elif epoca - mejor_epoca >= a['paciencia']:
            break
    return {'red': estado, 'media': datos.media.cpu(), 'desviacion': datos.desviacion.cpu(), 'mejor_epoca': mejor_epoca, 'auc_validacion': mejor}, pd.DataFrame(historia)


def _cargar(estado, dispositivo):
    red = crear().to(dispositivo)
    red.load_state_dict(estado['red'])
    return red


def nota_general(estado, minutos, senales, dispositivo):
    """La nota de cada minuto de un niño con la red que aprendió con los demás."""
    datos = Ventanas(ventanas(minutos), senales, dispositivo, estado['media'], estado['desviacion'])
    return por_minuto(datos.v, puntuar(_cargar(estado, dispositivo), datos))


def notas_ajustadas(estado, reparto_nino, minutos, senales, dispositivo, semilla, progreso=None):
    """En cada crisis, la red general se afina con el estudio del niño y pone nota al examen. Devuelve (notas, control).

    La escala (media y desviación) sigue siendo la de la red general. En cada vuelta se cogen todos los ⏳ y otra calma distinta, en igual número.
    """
    partes, control, a = [], [], P.AJUSTE
    grupos = list(reparto_nino.groupby('ronda'))
    for ronda, r in (grupos if progreso is None else progreso(grupos, desc='crisis', leave=False)):
        fijar_semillas(semilla)
        azar = np.random.default_rng(semilla)
        red = _cargar(estado, dispositivo)
        optimizador = torch.optim.AdamW(red.parameters(), lr=a['lr'], weight_decay=a['weight_decay'])
        e, x = r[r.entrenar], r[r.usar]
        datos = Ventanas(ventanas(minutos[minutos.id_clip.isin(e.id_clip)]), senales, dispositivo, estado['media'], estado['desviacion'], quitar_picos=True)
        pre, calma = (np.flatnonzero((datos.v.clase == c).to_numpy()) for c in ('preictal', 'interictal'))
        n = min(len(pre), len(calma))
        for _ in range(a['epocas']):
            red.train()
            elegidas = np.concatenate([azar.choice(pre, n, replace=False), azar.choice(calma, n, replace=False)])
            for p in _lotes(len(elegidas), azar):
                un_paso(red, datos, elegidas[p], optimizador)
        examen = Ventanas(ventanas(minutos[minutos.id_clip.isin(x.id_clip)]), senales, dispositivo, estado['media'], estado['desviacion'])
        partes.append(por_minuto(examen.v, puntuar(red, examen)).assign(ronda=ronda))
        control.append({'ronda': ronda, 'pre_ventanas': len(pre), 'calma_ventanas': len(calma), 'examen_en_estudio': int(e.id_clip.isin(x.id_clip).sum())})
        del datos, examen, red
    return pd.concat(partes, ignore_index=True), pd.DataFrame(control)
