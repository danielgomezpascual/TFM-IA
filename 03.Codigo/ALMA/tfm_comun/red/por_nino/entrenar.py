"""
Entrenar una red de 🧒 CHB-MIT y ponerle nota a unos clips: la red general (F03.04.CHB) y el ajuste a cada niño (F03.05.CHB).

Motivo para cambiar: que cambie cómo aprende la red (pérdida, optimizador, cuándo se para) o cómo se puntúa.

Imagen: fase_03_prediccion/chbmit/img/una_red_por_nino.png

Cómo aprende, en sencillo (lo mismo que en la Fase 3 antigua, pero con los clips de F02.05):
    - Una ÉPOCA es pasar una vez por todos los clips de 'aprende', en lotes de 128, barajados.
    - En cada lote, la red da su nota y se mide cuánto se equivoca (entropía cruzada: castiga mucho estar muy
      seguro y equivocarse), con el peso de cada clip (datos.py). AdamW mueve un poco los pesos para equivocarse menos.
    - Al acabar cada época se pone nota a los clips de 'valida' (la última crisis de cada niño de entrenamiento) y se
      mide la AUC DENTRO DE CADA NIÑO, haciendo la media. Dentro de cada niño, porque lo que importa es distinguir
      ⏳ de 💤 en el mismo niño, no distinguir a unos niños de otros.
    - PARADA TEMPRANA (red/entreno/parada_temprana.py): se guarda la red de la mejor época y, si en `paciencia`
      épocas seguidas no mejora, se para. La red final es la de la mejor época, no la de la última.
"""

import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch.nn import functional as F

from tfm_comun.red.entreno.parada_temprana import ParadaTemprana
from tfm_comun.red.por_nino.parametros import ENTRENO_GENERAL, LOTE_PUNTUAR


def una_epoca(red, datos, posiciones, optimizador, tamano_lote, reflejo, generador):
    """Una pasada por todos los clips de `posiciones`, barajados y en lotes. Devuelve la pérdida media (con pesos)."""
    red.train()
    posiciones = np.asarray(posiciones)
    orden = posiciones[torch.randperm(len(posiciones), generator=generador).numpy()]
    suma, peso_total = 0.0, 0.0
    for i in range(0, len(orden), tamano_lote):
        x, mascara, y, w = datos.lote(orden[i:i + tamano_lote], reflejo=reflejo, generador=generador)
        perdida = (F.binary_cross_entropy_with_logits(red(x, mascara), y, reduction='none') * w).sum() / w.sum()
        optimizador.zero_grad()
        perdida.backward()
        torch.nn.utils.clip_grad_norm_(red.parameters(), 1.0)      # evita pasos enormes por un lote raro
        optimizador.step()
        suma += perdida.item() * w.sum().item()
        peso_total += w.sum().item()
    return suma / max(peso_total, 1e-12)


def entrenar_fijo(red, datos, posiciones, ajustes, semilla=0):
    """Entrena `ajustes['epocas']` épocas, sin validación ni parada (el ajuste a cada niño, F03.05.CHB). Devuelve la red."""
    generador = torch.Generator().manual_seed(int(semilla))
    optimizador = torch.optim.AdamW(red.parameters(), lr=ajustes['lr'], weight_decay=ajustes['weight_decay'])
    for _ in range(ajustes['epocas']):
        una_epoca(red, datos, posiciones, optimizador, ajustes['tamano_lote'], ajustes['reflejo'], generador)
    red.eval()
    return red


@torch.no_grad()
def puntuar(red, datos, posiciones, lote=LOTE_PUNTUAR):
    """Nota de 0 a 1 de cada clip de `posiciones` (sin aprender, sin reflejo, sin dropout): array numpy."""
    red.eval()
    posiciones = np.asarray(posiciones)
    notas = [torch.sigmoid(red(*datos.lote(posiciones[i:i + lote])[:2])).float().cpu().numpy()
             for i in range(0, len(posiciones), lote)]
    return np.concatenate(notas) if notas else np.empty(0, dtype=np.float32)


def auc_media_ninos(nota, es_positivo, ninos):
    """Media de la AUC de cada niño (solo los que tienen las dos clases). NaN si ninguno las tiene."""
    t = pd.DataFrame({'nota': nota, 'y': np.asarray(es_positivo, dtype=int), 'nino': np.asarray(ninos)})
    aucs = [roc_auc_score(d.y, d.nota) for _, d in t.groupby('nino') if d.y.nunique() == 2]
    return float(np.mean(aucs)) if aucs else float('nan')


def entrenar_general(red, datos, aprende, valida, ninos_valida, ajustes=None, semilla=0, progreso=None):
    """Entrena una red general con parada temprana sobre la AUC media dentro de cada niño de validación.

    Parámetros:
        red: una red nueva, ya en su dispositivo. datos: ClipsEnMemoria con TODOS los clips de clips_aprender().
        aprende, valida: posiciones (filas de `datos`) para aprender y para validar.
        ninos_valida: el niño de cada posición de `valida`. ajustes: cambia algún valor de ENTRENO_GENERAL.
        progreso: opcional (tqdm) para ver las épocas.

    Devuelve:
        (red con los pesos de la mejor época, historial: una fila por época con perdida, auc_valida y segundos).
    """
    a = {**ENTRENO_GENERAL, **(ajustes or {})}
    generador = torch.Generator().manual_seed(int(semilla))
    optimizador = torch.optim.AdamW(red.parameters(), lr=a['lr'], weight_decay=a['weight_decay'])
    parada = ParadaTemprana(a['paciencia'])
    aprende, valida = np.asarray(aprende), np.asarray(valida)
    y_valida = datos.y[torch.as_tensor(valida, device=datos.y.device)].cpu().numpy()
    historial = []
    epocas = range(1, a['epocas_max'] + 1)
    for epoca in (epocas if progreso is None else progreso(epocas, leave=False)):
        inicio = time.perf_counter()
        # 1) Una época: todos los clips de 'aprende', barajados, en lotes
        perdida = una_epoca(red, datos, aprende, optimizador, a['tamano_lote'], a['reflejo'], generador)
        # 2) Validación: AUC media dentro de cada niño
        auc = auc_media_ninos(puntuar(red, datos, valida), y_valida, ninos_valida)
        mejora = parada.actualizar(auc, red, epoca)
        historial.append({'epoca': epoca, 'perdida': perdida, 'auc_valida': auc,
                          'mejor': mejora, 'segundos': time.perf_counter() - inicio})
        if parada.parar:
            break
    # 3) Quedarse con la mejor época
    if parada.mejor_estado is not None:
        red.load_state_dict(parada.mejor_estado)
    red.eval()
    return red, pd.DataFrame(historial)
