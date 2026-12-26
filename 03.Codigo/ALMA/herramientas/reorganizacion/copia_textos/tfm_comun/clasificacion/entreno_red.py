"""Entrenar la DCRNN de clasificación y ponerle nota a unas crisis.

Motivo para cambiar: que cambie cómo aprende la red de clasificación (pérdida, parada, lotes) o cómo se puntúa.

Cómo aprende, en sencillo (como la red de detección, pero con 4 clases):
    - Los clips de las crisis se guardan en memoria (ClipsEnMemoria, red/clips/en_memoria.py): son pocos (unos 30 MB).
    - Una ÉPOCA es pasar una vez por todas las crisis que aprenden, en lotes barajados. En cada lote se mide cuánto se
      equivoca (entropía cruzada de 4 clases) con el PESO DE CLASE de cada crisis (F04.01: las 4 clases suman lo
      mismo). AdamW mueve un poco los pesos para equivocarse menos. La mitad de los clips se reflejan izq. <-> der.
    - Al acabar cada época se mide la pérdida (con pesos) en los pacientes de validación. Se guarda la mejor época y,
      si en `paciencia` épocas no mejora, se para.
"""

import time

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from tfm_comun.clasificacion.modelos import etiquetas
from tfm_comun.red.clips.en_memoria import ClipsEnMemoria
from tfm_comun.red.entreno.parada_temprana import ParadaTemprana


def datos_en_memoria(lfft, crisis, dispositivo, globales=None, segundos_max=None):
    """ClipsEnMemoria con la clase (0-3) como etiqueta y el peso de clase como peso.

    Parámetros:
        lfft: clips (crisis, pasos, 16, 40) en el orden de `crisis`. crisis: filas de crisis_clasificacion_tusz.csv
            (con 'peso_clase' ya calculado para el entrenamiento de ese pliegue).
        globales: (media, desviación) del entrenamiento; si no se da, se calcula con estos clips.
        segundos_max: si se da, solo se ven los primeros segundos de cada clip (el resto pasa a relleno).
    """
    segundos = crisis.segundos_validos.to_numpy(float)
    if segundos_max is not None:
        segundos = np.minimum(segundos, segundos_max)
    filas = pd.DataFrame({'clase': crisis.clase_tang.to_numpy(), 'peso': crisis.peso_clase.to_numpy(float),
                          'segundos': segundos, 'patient': crisis.patient.to_numpy()})
    datos = ClipsEnMemoria(lfft, filas, 'CF', 'global', dispositivo, globales=globales)
    datos.y = torch.as_tensor(np.array(etiquetas(crisis)), dtype=torch.long, device=datos.dispositivo)   # 4 clases, no sí/no
    return datos


def una_epoca(red, datos, posiciones, optimizador, tamano_lote, reflejo, generador):
    """Una pasada por las crisis de `posiciones`. Devuelve la pérdida media (con pesos de clase)."""
    red.train()
    posiciones = np.asarray(posiciones)
    orden = posiciones[torch.randperm(len(posiciones), generator=generador).numpy()]
    suma, peso_total = 0.0, 0.0
    for i in range(0, len(orden), tamano_lote):
        x, mascara, y, w = datos.lote(orden[i:i + tamano_lote], reflejo=reflejo, generador=generador)
        perdida = (F.cross_entropy(red(x, mascara), y, reduction='none') * w).sum() / w.sum()
        optimizador.zero_grad()
        perdida.backward()
        torch.nn.utils.clip_grad_norm_(red.parameters(), 1.0)
        optimizador.step()
        suma += perdida.item() * w.sum().item()
        peso_total += w.sum().item()
    return suma / max(peso_total, 1e-12)


@torch.no_grad()
def probabilidades(red, datos, posiciones, lote=512):
    """Probabilidad de cada clase (suman 1) para cada crisis de `posiciones`: array (n, 4)."""
    red.eval()
    posiciones = np.asarray(posiciones)
    partes = [torch.softmax(red(*datos.lote(posiciones[i:i + lote])[:2]), dim=-1).float().cpu().numpy()
              for i in range(0, len(posiciones), lote)]
    return np.concatenate(partes) if partes else np.empty((0, 4), dtype=np.float32)


@torch.no_grad()
def perdida_validacion(red, datos, posiciones, lote=512):
    """Pérdida media (con pesos de clase) en unas crisis, sin aprender."""
    red.eval()
    posiciones = np.asarray(posiciones)
    suma, peso_total = 0.0, 0.0
    for i in range(0, len(posiciones), lote):
        x, mascara, y, w = datos.lote(posiciones[i:i + lote])
        suma += (F.cross_entropy(red(x, mascara), y, reduction='none') * w).sum().item()
        peso_total += w.sum().item()
    return suma / max(peso_total, 1e-12)


def entrenar(red, datos, aprende, valida, ajustes, semilla=0):
    """Entrena con parada temprana sobre la pérdida de validación. Devuelve (red de la mejor época, historial)."""
    generador = torch.Generator().manual_seed(int(semilla))
    optimizador = torch.optim.AdamW(red.parameters(), lr=ajustes['lr'], weight_decay=ajustes['weight_decay'])
    parada = ParadaTemprana(ajustes['paciencia'])
    historial = []
    for epoca in range(1, ajustes['epocas_max'] + 1):
        inicio = time.perf_counter()
        perdida = una_epoca(red, datos, aprende, optimizador, ajustes['tamano_lote'], ajustes['reflejo'], generador)
        valida_perdida = perdida_validacion(red, datos, valida)
        mejora = parada.actualizar(-valida_perdida, red, epoca)          # ParadaTemprana busca el máximo
        historial.append({'epoca': epoca, 'perdida': perdida, 'perdida_valida': valida_perdida, 'mejor': mejora,
                          'segundos': time.perf_counter() - inicio})
        if parada.parar:
            break
    if parada.mejor_estado is not None:
        red.load_state_dict(parada.mejor_estado)
    red.eval()
    return red, pd.DataFrame(historial)
