"""Ajustar CBraMod a nuestras crisis, juntarla con el sistema y decidir si entra (F05.25.TUSZ).

Motivo para cambiar: que cambie cómo se ajusta CBraMod, cómo se junta con el sistema o cuándo se acepta.

Se ajusta la red ENTERA (no solo la cabeza), con los mismos pliegues, pacientes de validación, pesos de clase y semillas que
nuestras redes. Los ajustes son los que usan sus autores para TUEV (finetune_main.py y finetune_trainer.py): AdamW, paso 1e-4
para CBraMod y 5e-4 para la cabeza, weight_decay 0,05, suavizado de etiquetas 0,1, lotes de 64, hasta 50 vueltas con el paso
bajando poco a poco. Como nuestras redes: se para cuando los fallos en validación llevan 10 vueltas sin bajar, y la mitad de
los clips se reflejan izquierda <-> derecha.

CONTROL: la misma red, con los mismos ajustes, pero SIN preentreno (pesos al azar). Si CBraMod no le gana, lo que ayuda no es
haber visto miles de horas de EEG.

    redes_de_los_pliegues()   las entrena y las guarda pliegue a pliegue: si se corta, sigue por donde iba
    examinar()                a cada clip le contesta la red que no vio a su paciente, cada semilla por separado
    mezclas(), juzgar()       juntarla con el sistema y la regla, fijada el 2026-12-21 ANTES de entrenar
"""

import time

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from tfm_comun.clasificacion import cbramod_red as CB
from tfm_comun.clasificacion.de_donde_sale import de_donde_sale  # noqa: F401 (el notebook lo usa como PC.de_donde_sale)
from tfm_comun.clasificacion.juzgar_mejora import diferencia
from tfm_comun.clasificacion.parametros import CLASES_3
from tfm_comun.clasificacion.pesos import pesos_por_clase
from tfm_comun.clasificacion.validacion_red import apartar_validacion, huella
from tfm_comun.red.clips.espejo import ORIGEN_ESPEJO_COMUN
from tfm_comun.red.entreno.parada_temprana import ParadaTemprana

AJUSTES = {'lr_cbramod': 1e-4, 'lr_cabeza': 0.001 * (64 / 256) ** 0.5, 'weight_decay': 5e-2, 'suavizado': 0.1, 'tamano_lote': 64,
           'epocas_max': 50, 'paciencia': 10, 'reflejo': 0.5, 'recorte_gradiente': 1.0}
SEMILLAS, FRACCION_VALIDA, LOTE_EXAMEN = (0, 1, 2), 0.1, 64
VERSIONES = ('CBraMod', 'sin preentreno')                       # la de verdad y su control
CANDIDATAS = ('CBraMod en vez de nuestra red', 'nuestra red + CBraMod')
MEJORA_MINIMA, NIVEL = 0.02, 1 - 0.05 / len(CANDIDATAS)


def mezclas(p_xgb, p_red, p_nueva):
    """Las dos formas de juntarla con el sistema (como en F05.22 y F05.23). XGBoost siempre pesa la mitad."""
    return {CANDIDATAS[0]: (p_xgb + p_nueva) / 2, CANDIDATAS[1]: p_xgb / 2 + p_red / 4 + p_nueva / 4}


def etiquetas(clips):
    return clips.clase_tang.map({c: i for i, c in enumerate(CLASES_3)}).to_numpy()


def _lote(x, y, w, posiciones, dispositivo, reflejo=0.0, generador=None):
    xb = torch.as_tensor(x[posiciones]).to(dispositivo).float()
    if reflejo > 0:
        elegidas = (torch.rand(len(xb), generator=generador) < reflejo).to(dispositivo)
        if elegidas.any():
            xb[elegidas] = xb[elegidas][:, torch.as_tensor(ORIGEN_ESPEJO_COMUN, device=dispositivo)]
    return xb, torch.as_tensor(y[posiciones], device=dispositivo), torch.as_tensor(w[posiciones], device=dispositivo, dtype=torch.float32)


@torch.no_grad()
def _perdida(red, x, y, w, posiciones, dispositivo):
    red.eval()
    suma, peso = 0.0, 0.0
    for i in range(0, len(posiciones), LOTE_EXAMEN):
        xb, yb, wb = _lote(x, y, w, posiciones[i:i + LOTE_EXAMEN], dispositivo)
        suma += (F.cross_entropy(red(xb), yb, reduction='none') * wb).sum().item()
        peso += wb.sum().item()
    return suma / max(peso, 1e-12)


def _entrenar(red, x, y, w, aprende, valida, semilla, dispositivo, aviso):
    A = AJUSTES
    generador = torch.Generator().manual_seed(int(semilla))
    grupos = [{'params': [p for n, p in red.named_parameters() if n.startswith('backbone.')], 'lr': A['lr_cbramod']},
              {'params': [p for n, p in red.named_parameters() if not n.startswith('backbone.')], 'lr': A['lr_cabeza']}]
    optimizador = torch.optim.AdamW(grupos, weight_decay=A['weight_decay'])
    baja = torch.optim.lr_scheduler.CosineAnnealingLR(optimizador, T_max=A['epocas_max'])
    parada, historial = ParadaTemprana(A['paciencia']), []
    for epoca in range(1, A['epocas_max'] + 1):
        inicio, suma, peso = time.perf_counter(), 0.0, 0.0
        red.train()
        orden = aprende[torch.randperm(len(aprende), generator=generador).numpy()]
        for i in range(0, len(orden), A['tamano_lote']):
            xb, yb, wb = _lote(x, y, w, orden[i:i + A['tamano_lote']], dispositivo, A['reflejo'], generador)
            perdida = (F.cross_entropy(red(xb), yb, reduction='none', label_smoothing=A['suavizado']) * wb).sum() / wb.sum()
            optimizador.zero_grad()
            perdida.backward()
            torch.nn.utils.clip_grad_norm_(red.parameters(), A['recorte_gradiente'])
            optimizador.step()
            suma, peso = suma + perdida.item() * wb.sum().item(), peso + wb.sum().item()
        baja.step()
        valida_perdida = _perdida(red, x, y, w, valida, dispositivo)
        mejora = parada.actualizar(-valida_perdida, red, epoca)
        historial.append({'epoca': epoca, 'perdida': suma / max(peso, 1e-12), 'perdida_valida': valida_perdida, 'mejor': bool(mejora),
                          'segundos': time.perf_counter() - inicio})
        aviso(historial[-1])
        if parada.parar:
            break
    red.load_state_dict(parada.mejor_estado)
    return red.eval(), historial


def redes_de_los_pliegues(clips, x, dispositivo, carpeta, version, preentreno, huella_pesos, aviso=lambda k, s, f: None):
    """({pliegue: [redes]}, historial, pliegues leídos de disco) de una versión ('CBraMod' o 'sin preentreno').
    x: la señal de clips_crudos (en float16; se sube a la tarjeta lote a lote). Los pesos se guardan en float16."""
    assert version in VERSIONES
    carpeta.mkdir(parents=True, exist_ok=True)
    y = etiquetas(clips)
    resultado, historiales, leidos = {}, [], 0
    for k in sorted(int(p) for p in clips.pliegue.unique()):
        codigo = huella('cbramod', version, huella_pesos if version == 'CBraMod' else None, AJUSTES, list(SEMILLAS), FRACCION_VALIDA, k, sorted(clips.crisis_id))
        ruta = carpeta / f'{version.replace(" ", "_")}_pliegue_{k}.pt'
        guardado = torch.load(ruta, map_location='cpu', weights_only=True) if ruta.exists() else {}
        if guardado.get('huella') != codigo:
            fuera = np.flatnonzero((clips.pliegue != k).to_numpy())
            entreno = clips.iloc[fuera].reset_index(drop=True)
            w = np.zeros(len(clips), np.float32)
            w[fuera] = entreno.clase_tang.map(pesos_por_clase(entreno)).to_numpy(np.float32)
            valida = apartar_validacion(entreno, FRACCION_VALIDA, semilla=k)                # los mismos pacientes que nuestras redes
            estados, historial = [], []
            for semilla in SEMILLAS:
                red = CB.crear(semilla, dispositivo, preentreno if version == 'CBraMod' else None)
                red, h = _entrenar(red, x, y, w, fuera[~valida], fuera[valida], semilla, dispositivo, lambda f, s=semilla: aviso(k, s, f))
                estados.append({n: v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu() for n, v in red.state_dict().items()})
                historial += [{**f, 'pliegue': int(k), 'semilla': int(semilla)} for f in h]
                del red
                if dispositivo.type == 'cuda':
                    torch.cuda.empty_cache()
            guardado = {'huella': codigo, 'estados': estados, 'historial': historial}
            torch.save(guardado, ruta)
        else:
            leidos += 1
        # Siempre se usan las redes tal como quedan guardadas: hoy y al volver a ejecutar salen las mismas notas
        redes = []
        for estado in guardado['estados']:
            red = CB.crear(0, dispositivo)
            red.load_state_dict({n: v.float() if v.is_floating_point() else v for n, v in estado.items()})
            redes.append(red.eval())
        resultado[k] = redes
        historiales += guardado['historial']
    return resultado, pd.DataFrame(historiales).assign(version=version), leidos


@torch.no_grad()
def examinar(redes, clips, x, dispositivo):
    """(semillas, n, 3): probabilidad de cada tipo, de la red que NO vio a ese paciente, una capa por semilla."""
    p = np.full((len(SEMILLAS), len(clips), len(CLASES_3)), np.nan, np.float32)
    for k, las_redes in redes.items():
        s = np.flatnonzero((clips.pliegue == k).to_numpy())
        for i, red in enumerate(las_redes):
            red.eval()
            for a in range(0, len(s), LOTE_EXAMEN):
                trozo = s[a:a + LOTE_EXAMEN]
                p[i, trozo] = torch.softmax(red(torch.as_tensor(x[trozo]).to(dispositivo).float()), dim=-1).cpu().numpy()
    assert np.isfinite(p).all()
    return p


def _texto(d):
    return '{:+.3f} [{:+.3f}, {:+.3f}]'.format(*d).replace(',', ';').replace('.', ',').replace(';', ',')


def juzgar(nuevas, antes, gemelas):
    """(tabla, la elegida o None). nuevas: {candidata: {'inicio', 'desplazados': notas}}; antes: igual, del sistema definitivo;
    gemelas: {candidata: notas del inicio} de la misma mezcla con la CBraMod SIN preentreno.
    Pasa si cumple las cuatro: a) la media de la F1 de focales y generalizadas sube al menos MEJORA_MINIMA con el clip del inicio;
    b) el intervalo (NIVEL) queda por encima de 0; c) con los clips desplazados no empeora con claridad; d) gana a su gemela sin
    preentreno. Si pasan las dos, la que más sube."""
    filas, sube = {}, {}
    for c in CANDIDATAS:
        d, p = (diferencia(nuevas[c][e], antes[e], NIVEL) for e in ('inicio', 'desplazados'))
        g = diferencia(nuevas[c]['inicio'], gemelas[c], NIVEL)
        pasa = d[0] >= MEJORA_MINIMA and d[1] > 0 and p[2] >= 0 and g[0] > 0
        filas[c] = {'a y b) clip del inicio': _texto(d), 'c) desplazados': _texto(p), 'd) frente a su gemela sin preentreno': _texto(g), 'pasa': bool(pasa)}
        if pasa:
            sube[c] = d[0]
    return pd.DataFrame(filas).T.rename_axis('candidata'), (max(sube, key=sube.get) if sube else None)
