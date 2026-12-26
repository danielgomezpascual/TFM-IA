"""La red de clasificación que, además del tipo de crisis, aprende EN QUÉ CANALES está ocurriendo (F05.14.TUSZ).

Motivo para cambiar: que cambie la tarea extra de los canales o cómo se aprende junto con el tipo.

Es la red de red.py con una salida más. Comparten todo lo que lee el EEG (el codificador):
    salida 1   el tipo de crisis (CF, GN, AB): la de siempre
    salida 2   para cada segundo y canal, si hay crisis ahí. Solo se usa al aprender
Pérdida = fallos en el tipo + PESO_CANALES × fallos en los canales.
La red GEMELA es la misma, con las mismas semillas, pliegues, lotes y preentreno, pero con peso 0: ignora los canales.
Todo lo demás (ajustes, pesos de clase, parada) es como en F05.08.TUSZ. Se para mirando solo los fallos en el TIPO.
"""

import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from tfm_comun.clasificacion.clases import clases_presentes
from tfm_comun.clasificacion.entreno_red import datos_en_memoria, perdida_validacion, probabilidades
from tfm_comun.clasificacion.pesos import pesos_por_clase
from tfm_comun.clasificacion.red import RedDCRNNClasificacion
from tfm_comun.clasificacion.validacion_red import apartar_validacion, huella
from tfm_comun.red.clips.normalizar import estadisticos_globales
from tfm_comun.red.entreno.parada_temprana import ParadaTemprana
from tfm_comun.red.redes.dcrnn_clip import ultimo_real
from tfm_comun.red.reproducibilidad import fijar_semillas

PESO_CANALES = 0.5            # fijado antes de entrenar; no se busca el mejor


class RedConCanales(RedDCRNNClasificacion):
    """red(x, mascara) da las notas del tipo, como siempre; red.las_dos(x, mascara) da también las de cada canal."""

    def __init__(self, memoria=64, **resto):
        super().__init__(memoria=memoria, **resto)
        self.canales = nn.Linear(memoria, 1)

    def las_dos(self, x, mascara=None):
        memorias = self.codificador(x)                                             # (lote, segundos, canales, memoria)
        lote, pasos = x.shape[:2]
        ultimo = ultimo_real(mascara, pasos, lote, x.device)
        en_el_ultimo = memorias[torch.arange(lote, device=x.device), ultimo]
        return self.final(en_el_ultimo.max(dim=1).values), self.canales(memorias).squeeze(-1)


def crear_red_canales(arquitectura, semilla, dispositivo, codificador):
    fijar_semillas(semilla)
    red = RedConCanales(**arquitectura).to(dispositivo)
    red.codificador.load_state_dict(codificador)
    return red


def _fallos_canales(notas, objetivo, mascara):
    """Fallos medios en los canales de cada clip, sin contar el relleno."""
    valido = mascara[:, :, None].float().expand_as(objetivo)
    fallos = F.binary_cross_entropy_with_logits(notas, objetivo, reduction='none') * valido
    return fallos.sum(dim=(1, 2)) / valido.sum(dim=(1, 2)).clamp(min=1)


def una_epoca(red, datos, objetivo, posiciones, optimizador, ajustes, peso_canales, generador):
    """Una pasada por los clips. Devuelve (fallos en el tipo, fallos en los canales)."""
    red.train()
    orden = posiciones[torch.randperm(len(posiciones), generator=generador).numpy()]
    suma_tipo = suma_canales = total = 0.0
    for i in range(0, len(orden), ajustes['tamano_lote']):
        pos = orden[i:i + ajustes['tamano_lote']]
        x, mascara, y, w = datos.lote(pos)
        marcas = objetivo[torch.as_tensor(pos, device=objetivo.device)]
        # El reflejo izquierda <-> derecha, aquí, para darle la vuelta también a los canales marcados
        elegidas = (torch.rand(len(x), generator=generador) < ajustes['reflejo']).to(x.device)
        if elegidas.any():
            x[elegidas] = x[elegidas][:, :, datos.origen_espejo]
            marcas[elegidas] = marcas[elegidas][:, :, datos.origen_espejo]
        notas_tipo, notas_canales = red.las_dos(x, mascara)
        tipo = (F.cross_entropy(notas_tipo, y, reduction='none') * w).sum() / w.sum()
        canales = (_fallos_canales(notas_canales, marcas, mascara) * w).sum() / w.sum()
        perdida = tipo + peso_canales * canales if peso_canales else tipo
        optimizador.zero_grad()
        perdida.backward()
        torch.nn.utils.clip_grad_norm_(red.parameters(), 1.0)
        optimizador.step()
        peso = w.sum().item()
        suma_tipo, suma_canales, total = suma_tipo + tipo.item() * peso, suma_canales + canales.item() * peso, total + peso
    return suma_tipo / total, suma_canales / total


def entrenar(red, datos, objetivo, aprende, valida, ajustes, peso_canales, semilla):
    """Entrena hasta que los fallos en el TIPO dejan de bajar en validación. Devuelve (red, historial)."""
    generador = torch.Generator().manual_seed(int(semilla))
    optimizador = torch.optim.AdamW(red.parameters(), lr=ajustes['lr'], weight_decay=ajustes['weight_decay'])
    parada, historial = ParadaTemprana(ajustes['paciencia']), []
    for epoca in range(1, ajustes['epocas_max'] + 1):
        inicio = time.perf_counter()
        tipo, canales = una_epoca(red, datos, objetivo, aprende, optimizador, ajustes, peso_canales, generador)
        valida_tipo = perdida_validacion(red, datos, valida)
        mejora = parada.actualizar(-valida_tipo, red, epoca)
        historial.append({'epoca': epoca, 'fallos_tipo': tipo, 'fallos_canales': canales, 'fallos_tipo_valida': valida_tipo,
                          'mejor': mejora, 'segundos': time.perf_counter() - inicio})
        if parada.parar:
            break
    red.load_state_dict(parada.mejor_estado)
    red.eval()
    return red, pd.DataFrame(historial)


def redes_de_un_pliegue(clips, lfft, objetivo, k, arquitectura, ajustes, semillas, fraccion, codificador, peso_canales, dispositivo):
    """(redes, globales, historial) del pliegue k, entrenadas con los OTROS pliegues, como validacion_red.redes_pliegue()."""
    fuera = (clips.pliegue != k).to_numpy()
    entreno = clips[fuera].reset_index(drop=True)
    entreno = entreno.assign(peso_clase=entreno.clase_tang.map(pesos_por_clase(entreno)))
    globales = estadisticos_globales(lfft[fuera])
    datos = datos_en_memoria(lfft[fuera], entreno, dispositivo, globales)
    marcas = torch.as_tensor(objetivo[fuera], dtype=torch.float32, device=datos.dispositivo)
    valida = apartar_validacion(entreno, fraccion, semilla=k)
    redes, historiales = [], []
    for semilla in semillas:
        red = crear_red_canales(arquitectura, semilla, dispositivo, codificador)
        red, historial = entrenar(red, datos, marcas, np.flatnonzero(~valida), np.flatnonzero(valida), ajustes, peso_canales, semilla)
        redes.append(red)
        historiales.append(historial.assign(pliegue=int(k), semilla=semilla))
    return redes, globales, pd.concat(historiales, ignore_index=True)


def redes_de_los_pliegues(nombre, clips, lfft, objetivo, arquitectura, ajustes, semillas, fraccion, codificador, peso_canales,
                          dispositivo, carpeta, base_huella, reentrenar=False, progreso=lambda x, **k: x):
    """({pliegue: (redes, globales)}, historial, leídos de disco). Guarda cada pliegue al acabar: si se corta, sigue por ahí."""
    carpeta.mkdir(parents=True, exist_ok=True)
    resultado, historiales, leidos = {}, [], 0
    for k in progreso(sorted(int(p) for p in clips.pliegue.unique()), desc=nombre):
        codigo = huella(base_huella, nombre, arquitectura, ajustes, list(semillas), fraccion, peso_canales, k, sorted(clips.crisis_id),
                        float(objetivo.sum()))
        ruta = carpeta / f'{nombre}_pliegue_{k}.pt'
        guardado = torch.load(ruta, map_location='cpu', weights_only=True) if ruta.exists() and not reentrenar else {}
        if guardado.get('huella') == codigo:
            redes = []
            for estado in guardado['estados']:
                red = RedConCanales(**arquitectura).to(dispositivo)
                red.load_state_dict(estado)
                redes.append(red.eval())
            globales = guardado['media'].numpy(), guardado['desviacion'].numpy()
            historial, leidos = pd.DataFrame(guardado['historial']), leidos + 1
        else:
            redes, globales, historial = redes_de_un_pliegue(clips, lfft, objetivo, k, arquitectura, ajustes, semillas, fraccion,
                                                             codificador, peso_canales, dispositivo)
            torch.save({'huella': codigo, 'estados': [{n: v.detach().cpu() for n, v in red.state_dict().items()} for red in redes],
                        'media': torch.as_tensor(globales[0]), 'desviacion': torch.as_tensor(globales[1]),
                        'historial': [{n: (v.item() if hasattr(v, 'item') else v) for n, v in f.items()} for f in historial.to_dict('records')]}, ruta)
        resultado[k] = (redes, globales)
        historiales.append(historial)
    return resultado, pd.concat(historiales, ignore_index=True), leidos


@torch.no_grad()
def examinar(redes, clips, lfft, dispositivo, con_canales=False, lote=512):
    """A cada clip le pone nota la red que NO vio a su paciente (media de sus semillas).

    Devuelve: probabilidad de cada clase (n, 3) y, si con_canales, la de cada segundo y canal (n, 12, 16).
    Aquí no entra ninguna anotación: solo el EEG.
    """
    p_tipo = np.full((len(clips), len(clases_presentes(clips.clase_tang))), np.nan, dtype=np.float32)
    p_canales = np.full(lfft.shape[:3], np.nan, dtype=np.float32) if con_canales else None
    for k, (las_redes, globales) in redes.items():
        suyos = (clips.pliegue == k).to_numpy()
        if not suyos.any():
            continue
        datos = datos_en_memoria(lfft[suyos], clips[suyos].assign(peso_clase=1.0).reset_index(drop=True), dispositivo, globales)
        todas = np.arange(int(suyos.sum()))
        p_tipo[suyos] = np.mean([probabilidades(red, datos, todas) for red in las_redes], axis=0)
        if con_canales:
            partes = []
            for i in range(0, len(todas), lote):
                x, mascara, _, _ = datos.lote(todas[i:i + lote])
                partes.append(torch.stack([torch.sigmoid(red.las_dos(x, mascara)[1]) for red in las_redes]).mean(0).cpu().numpy())
            p_canales[suyos] = np.concatenate(partes)
    return p_tipo, p_canales
