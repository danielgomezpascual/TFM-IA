"""Ajustar la red de Tang a nuestras crisis, juntarla con el sistema y decidir si entra (F05.26.TUSZ).

Motivo para cambiar: que cambie cómo se ajusta la red de Tang, cómo se junta con el sistema o cuándo se acepta.

Aprende los CUATRO grupos de Tang (CF, GN, AB, CT), como en su artículo: así se puede comparar con él. Para nuestro sistema
de tres grupos, las tónico-clónicas (CT) se suman a las generalizadas, que es donde van en nuestro sistema.

Se ajusta la red ENTERA (también las capas preentrenadas), con los mismos pliegues, pacientes de validación y semillas que
nuestras redes. Los ajustes son los de Tang para clasificar (README y args.py): Adam, paso 3e-4 que baja poco a poco (coseno,
60 vueltas), weight_decay 5e-4, lotes de 40, dropout 0,5, recorte del gradiente a 5, y la mitad de los clips reflejados
izquierda <-> derecha y con la amplitud multiplicada por 0,8-1,2. Dos cosas como en nuestras redes: cada grupo pesa lo mismo
y se para cuando los fallos en validación llevan 5 vueltas (la paciencia de Tang) sin bajar.

CONTROL: la misma red, con los mismos ajustes, SIN preentreno (pesos al azar). Si la de Tang no le gana, lo que ayuda no es su
preentreno.

    redes_de_los_pliegues()   las entrena y las guarda pliegue a pliegue: si se corta, sigue por donde iba
    examinar()                a cada clip le contesta la red que no vio a su paciente, cada semilla por separado
    a_tres()                  de cuatro grupos a los tres del sistema (CT dentro de GN)
    mezclas(), juzgar()       juntarla con el sistema y la regla, fijada el 2026-12-21 ANTES de entrenar
"""

import time

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from tfm_comun.clasificacion import tang_red as TR
from tfm_comun.clasificacion.clips_tang import pasos_con_senal
from tfm_comun.clasificacion.cuatro_grupos import GRUPOS_4, TIPOS_CT
from tfm_comun.clasificacion.juzgar_mejora import diferencia
from tfm_comun.clasificacion.parametros import CLASES_3
from tfm_comun.clasificacion.validacion_red import apartar_validacion, huella
from tfm_comun.red.entreno.parada_temprana import ParadaTemprana

AJUSTES = {'lr': 3e-4, 'weight_decay': 5e-4, 'tamano_lote': 40, 'epocas_max': 60, 'paciencia': 5, 'reflejo': 0.5,
           'escala': (0.8, 1.2), 'recorte_gradiente': 5.0}
SEMILLAS, FRACCION_VALIDA, LOTE_EXAMEN = (0, 1, 2), 0.1, 128
VERSIONES = ('Tang', 'sin preentreno')                         # la de verdad y su control
CANDIDATAS = ('Tang en vez de nuestra red', 'nuestra red + Tang', 'Tang sola')
MEJORA_MINIMA, NIVEL = 0.02, 1 - 0.05 / len(CANDIDATAS)


def grupos(clips):
    """El grupo de Tang de cada clip: CT si es tcsz o tnsz; si no, el de nuestro sistema."""
    return np.where(clips.tipo.isin(TIPOS_CT), 'CT', clips.clase_tang)


def etiquetas(clips):
    return pd.Series(grupos(clips)).map({g: i for i, g in enumerate(GRUPOS_4)}).to_numpy()


def a_tres(p4):
    """(..., 4) en el orden CF, GN, AB, CT -> (..., 3) en el orden de CLASES_3, con CT sumada a GN."""
    cuatro = dict(zip(GRUPOS_4, np.moveaxis(np.asarray(p4), -1, 0)))
    cuatro['GN'] = cuatro['GN'] + cuatro.pop('CT')
    return np.stack([cuatro[c] for c in CLASES_3], axis=-1)


def mezclas(p_xgb, p_red, p_nueva):
    """Las tres formas de juntarla con el sistema (las dos de F05.22-F05.25 y ella sola). p_nueva ya en tres grupos."""
    return {CANDIDATAS[0]: (p_xgb + p_nueva) / 2, CANDIDATAS[1]: p_xgb / 2 + p_red / 4 + p_nueva / 4, CANDIDATAS[2]: p_nueva}


def _pesos(clips):
    """Cada grupo pesa lo mismo en total (como pesos.pesos_por_clase, pero con los cuatro grupos)."""
    g = pd.Series(grupos(clips))
    n = g.value_counts()
    return g.map({c: n.sum() / (len(n) * k) for c, k in n.items()}).to_numpy(np.float32)


def _lote(x, pasos, y, posiciones, dispositivo, soportes, aumentar=False, generador=None):
    """(x, pasos, soporte, y) de un lote. x se normaliza como Tang; los pasos sin señal quedan a 0 (su relleno)."""
    xb = torch.as_tensor(x[posiciones]).float()
    reflejados = torch.zeros(len(xb), dtype=torch.bool)
    if aumentar:
        reflejados = torch.rand(len(xb), generator=generador) < AJUSTES['reflejo']
        if reflejados.any():
            xb[reflejados] = xb[reflejados][:, :, torch.as_tensor(TR.ORIGEN_ESPEJO)]
        bajo, alto = AJUSTES['escala']
        xb += torch.log(bajo + (alto - bajo) * torch.rand(len(xb), 1, 1, 1, generator=generador))     # amplitud × 0,8-1,2
    xb = (xb - TR.MEDIA_TANG) / TR.DESVIACION_TANG
    pb = torch.as_tensor(pasos[posiciones])
    xb[torch.arange(TR.PASOS)[None, :] >= pb[:, None]] = 0.0
    normal, reflejado = soportes
    sb = torch.where(reflejados[:, None, None], reflejado[None], normal[None])
    return xb.to(dispositivo), pb, sb.to(dispositivo), torch.as_tensor(y[posiciones], device=dispositivo)


@torch.no_grad()
def _perdida(red, x, pasos, y, w, posiciones, dispositivo, soportes):
    red.eval()
    suma, peso = 0.0, 0.0
    for i in range(0, len(posiciones), LOTE_EXAMEN):
        trozo = posiciones[i:i + LOTE_EXAMEN]
        xb, pb, sb, yb = _lote(x, pasos, y, trozo, dispositivo, soportes)
        wb = torch.as_tensor(w[trozo], device=dispositivo)
        suma += (F.cross_entropy(red(xb, pb, sb), yb, reduction='none') * wb).sum().item()
        peso += wb.sum().item()
    return suma / max(peso, 1e-12)


def _entrenar(red, x, pasos, y, w, aprende, valida, semilla, dispositivo, soportes, aviso):
    A = AJUSTES
    generador = torch.Generator().manual_seed(int(semilla))
    optimizador = torch.optim.Adam(red.parameters(), lr=A['lr'], weight_decay=A['weight_decay'])
    baja = torch.optim.lr_scheduler.CosineAnnealingLR(optimizador, T_max=A['epocas_max'])
    parada, historial = ParadaTemprana(A['paciencia']), []
    for epoca in range(1, A['epocas_max'] + 1):
        inicio, suma, peso = time.perf_counter(), 0.0, 0.0
        red.train()
        orden = aprende[torch.randperm(len(aprende), generator=generador).numpy()]
        for i in range(0, len(orden), A['tamano_lote']):
            trozo = orden[i:i + A['tamano_lote']]
            xb, pb, sb, yb = _lote(x, pasos, y, trozo, dispositivo, soportes, True, generador)
            wb = torch.as_tensor(w[trozo], device=dispositivo)
            perdida = (F.cross_entropy(red(xb, pb, sb), yb, reduction='none') * wb).sum() / wb.sum()
            optimizador.zero_grad()
            perdida.backward()
            torch.nn.utils.clip_grad_norm_(red.parameters(), A['recorte_gradiente'])
            optimizador.step()
            suma, peso = suma + perdida.item() * wb.sum().item(), peso + wb.sum().item()
        baja.step()
        valida_perdida = _perdida(red, x, pasos, y, w, valida, dispositivo, soportes)
        mejora = parada.actualizar(-valida_perdida, red, epoca)
        historial.append({'epoca': epoca, 'perdida': suma / max(peso, 1e-12), 'perdida_valida': valida_perdida, 'mejor': bool(mejora),
                          'segundos': time.perf_counter() - inicio})
        aviso(historial[-1])
        if parada.parar:
            break
    red.load_state_dict(parada.mejor_estado)
    return red.eval(), historial


def redes_de_los_pliegues(clips, x, segundos_validos, dispositivo, soportes, carpeta, version, preentreno, huella_pesos,
                          aviso=lambda k, s, f: None):
    """({pliegue: [redes]}, historial, pliegues leídos de disco) de una versión ('Tang' o 'sin preentreno').
    x: la log-FFT de clips_tang, sin normalizar (float16). Los pesos se guardan en float16."""
    assert version in VERSIONES
    carpeta.mkdir(parents=True, exist_ok=True)
    y, pasos = etiquetas(clips), pasos_con_senal(segundos_validos)
    resultado, historiales, leidos = {}, [], 0
    for k in sorted(int(p) for p in clips.pliegue.unique()):
        codigo = huella('tang', version, huella_pesos if version == 'Tang' else None, AJUSTES, TR.ARQUITECTURA, list(SEMILLAS),
                        FRACCION_VALIDA, k, sorted(clips.crisis_id))
        ruta = carpeta / f'{version.replace(" ", "_")}_pliegue_{k}.pt'
        guardado = torch.load(ruta, map_location='cpu', weights_only=True) if ruta.exists() else {}
        if guardado.get('huella') != codigo:
            fuera = np.flatnonzero((clips.pliegue != k).to_numpy())
            entreno = clips.iloc[fuera].reset_index(drop=True)
            w = np.zeros(len(clips), np.float32)
            w[fuera] = _pesos(entreno)
            valida = apartar_validacion(entreno, FRACCION_VALIDA, semilla=k)                # los mismos pacientes que nuestras redes
            estados, historial = [], []
            for semilla in SEMILLAS:
                red = TR.crear(semilla, dispositivo, len(GRUPOS_4), preentreno if version == 'Tang' else None)
                red, h = _entrenar(red, x, pasos, y, w, fuera[~valida], fuera[valida], semilla, dispositivo, soportes,
                                   lambda f, s=semilla: aviso(k, s, f))
                estados.append({n: v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu() for n, v in red.state_dict().items()})
                historial += [{**f, 'pliegue': int(k), 'semilla': int(semilla)} for f in h]
                del red
                if torch.device(dispositivo).type == 'cuda':
                    torch.cuda.empty_cache()
            guardado = {'huella': codigo, 'estados': estados, 'historial': historial}
            torch.save(guardado, ruta)
        else:
            leidos += 1
        # Siempre se usan las redes tal como quedan guardadas: hoy y al volver a ejecutar salen las mismas notas
        redes = []
        for estado in guardado['estados']:
            red = TR.crear(0, dispositivo, len(GRUPOS_4))
            red.load_state_dict({n: v.float() if v.is_floating_point() else v for n, v in estado.items()})
            redes.append(red.eval())
        resultado[k] = redes
        historiales += guardado['historial']
    return resultado, pd.DataFrame(historiales).assign(version=version), leidos


@torch.no_grad()
def examinar(redes, clips, x, segundos_validos, dispositivo, soportes):
    """(semillas, n, 4): probabilidad de cada grupo de Tang, de la red que NO vio a ese paciente, una capa por semilla."""
    y, pasos = np.zeros(len(clips), np.int64), pasos_con_senal(segundos_validos)
    p = np.full((len(SEMILLAS), len(clips), len(GRUPOS_4)), np.nan, np.float32)
    for k, las_redes in redes.items():
        s = np.flatnonzero((clips.pliegue == k).to_numpy())
        for i, red in enumerate(las_redes):
            red.eval()
            for a in range(0, len(s), LOTE_EXAMEN):
                trozo = s[a:a + LOTE_EXAMEN]
                xb, pb, sb, _ = _lote(x, pasos, y, trozo, dispositivo, soportes)
                p[i, trozo] = torch.softmax(red(xb, pb, sb), dim=-1).cpu().numpy()
    assert np.isfinite(p).all()
    return p


def _texto(d):
    return '{:+.3f} [{:+.3f}, {:+.3f}]'.format(*d).replace(',', ';').replace('.', ',').replace(';', ',')


def juzgar(nuevas, antes, gemelas):
    """(tabla, la elegida o None). nuevas: {candidata: {'inicio', 'desplazados': notas}}; antes: igual, del sistema definitivo;
    gemelas: {candidata: notas del inicio} de la misma mezcla con la red SIN preentreno.
    Pasa si cumple las cuatro: a) la media de la F1 de focales y generalizadas sube al menos MEJORA_MINIMA con el clip del inicio;
    b) el intervalo (NIVEL) queda por encima de 0; c) con los clips desplazados no empeora con claridad; d) gana a su gemela sin
    preentreno. Si pasa más de una, la que más sube."""
    filas, sube = {}, {}
    for c in CANDIDATAS:
        d, p = (diferencia(nuevas[c][e], antes[e], NIVEL) for e in ('inicio', 'desplazados'))
        g = diferencia(nuevas[c]['inicio'], gemelas[c], NIVEL)
        pasa = d[0] >= MEJORA_MINIMA and d[1] > 0 and p[2] >= 0 and g[0] > 0
        filas[c] = {'a y b) clip del inicio': _texto(d), 'c) desplazados': _texto(p), 'd) frente a su gemela sin preentreno': _texto(g), 'pasa': bool(pasa)}
        if pasa:
            sube[c] = d[0]
    return pd.DataFrame(filas).T.rename_axis('candidata'), (max(sube, key=sube.get) if sube else None)


def no_vistos(notas, pacientes_preentreno):
    """Las notas solo de los pacientes que el preentreno de Tang NO vio (ni siquiera sin etiquetas)."""
    return notas[~notas.patient.isin(pacientes_preentreno)].reset_index(drop=True)
