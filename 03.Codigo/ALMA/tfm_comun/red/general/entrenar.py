"""
Entrenar la red general de 🏥 TUSZ con parada temprana sobre la AUC de los pacientes de validación.

Motivo para cambiar: que cambie cómo aprende la red general (criterio de parada, pérdida, optimizador).

Cómo aprende, en sencillo (lo mismo que en 🧒 CHB-MIT, red/por_nino/entrenar.py):
    - Una ÉPOCA es pasar una vez por todos los clips que aprenden, en lotes barajados.
    - En cada lote se mide cuánto se equivoca (entropía cruzada) con el peso de cada clip (F02.06.TUSZ: en cada
      paciente, ⚡ y 💤 pesan lo mismo). AdamW mueve un poco los pesos para equivocarse menos.
    - Al acabar cada época, AUC en los pacientes de validación (con sus pesos). Se guarda la mejor época y, si en
      `paciencia` épocas no mejora, se para. La red final es la de la mejor época.
"""

import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from tfm_comun.red.entreno.parada_temprana import ParadaTemprana
from tfm_comun.red.general.parametros import ENTRENO, LOTE_PUNTUAR
from tfm_comun.red.por_nino.entrenar import puntuar, una_epoca


def entrenar_red_general(red, datos, aprende, valida, ajustes=None, semilla=0, progreso=None):
    """Entrena una red con parada temprana.

    Parámetros:
        red: red nueva, ya en su dispositivo. datos: ClipsEnMemoria con los clips de entrenamiento.
        aprende, valida: posiciones (filas de `datos`). ajustes: cambia algún valor de ENTRENO.
    Devuelve: (red con los pesos de la mejor época, historial: una fila por época).
    """
    a = {**ENTRENO, **(ajustes or {})}
    generador = torch.Generator().manual_seed(int(semilla))
    optimizador = torch.optim.AdamW(red.parameters(), lr=a['lr'], weight_decay=a['weight_decay'])
    parada = ParadaTemprana(a['paciencia'])
    aprende, valida = np.asarray(aprende), np.asarray(valida)
    indice = torch.as_tensor(valida, device=datos.y.device)
    y_valida, w_valida = datos.y[indice].cpu().numpy(), datos.w[indice].cpu().numpy()
    historial = []
    epocas = range(1, a['epocas_max'] + 1)
    for epoca in (epocas if progreso is None else progreso(epocas, leave=False)):
        inicio = time.perf_counter()
        # 1) Una época
        perdida = una_epoca(red, datos, aprende, optimizador, a['tamano_lote'], a['reflejo'], generador)
        # 2) Validación: AUC de los pacientes apartados (con sus pesos)
        auc = float(roc_auc_score(y_valida, puntuar(red, datos, valida, LOTE_PUNTUAR), sample_weight=w_valida))
        mejora = parada.actualizar(auc, red, epoca)
        historial.append({'epoca': epoca, 'perdida': perdida, 'auc_valida': auc, 'mejor': mejora,
                          'segundos': time.perf_counter() - inicio})
        if parada.parar:
            break
    # 3) Quedarse con la mejor época
    if parada.mejor_estado is not None:
        red.load_state_dict(parada.mejor_estado)
    red.eval()
    return red, pd.DataFrame(historial)
