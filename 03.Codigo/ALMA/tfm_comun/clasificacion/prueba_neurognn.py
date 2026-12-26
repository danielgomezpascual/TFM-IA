"""Entrenar NeuroGNN con nuestros pliegues y decidir si entra en el sistema (F05.22.TUSZ).

Motivo para cambiar: que cambie cómo se entrena NeuroGNN, cómo se junta con el sistema o cuándo se acepta.

Aprende con los mismos clips, pliegues, pacientes de validación, pesos de clase y semillas que nuestras redes. El optimizador es
el de sus autores (Adam, 2e-4, lotes de 40, hasta 60 vueltas, bajando el paso poco a poco). Se para como las nuestras: cuando
los fallos en validación dejan de bajar.
    redes_de_los_pliegues()  las entrena y las guarda pliegue a pliegue: si se corta, sigue por donde iba
    examinar()               a cada clip le contesta la red que no vio a su paciente
    juzgar()                 la regla, fijada el 2026-12-20 ANTES de entrenar
"""

import time

import numpy as np
import pandas as pd
import torch

from tfm_comun.clasificacion import neurognn as NG
from tfm_comun.clasificacion.entreno_red import datos_en_memoria, perdida_validacion, probabilidades, una_epoca
from tfm_comun.clasificacion.juzgar_mejora import diferencia
from tfm_comun.clasificacion.pesos import pesos_por_clase
from tfm_comun.clasificacion.validacion_red import apartar_validacion, huella
from tfm_comun.red.clips.normalizar import estadisticos_globales
from tfm_comun.red.entreno.parada_temprana import ParadaTemprana

AJUSTES = {'lr': 2e-4, 'weight_decay': 5e-4, 'tamano_lote': 40, 'epocas_max': 60, 'paciencia': 10, 'reflejo': 0.5}
ARQUITECTURA = {'n_clases': 3, 'n_frecuencias': 40}
SEMILLAS, FRACCION_VALIDA = (0, 1, 2), 0.1
CANDIDATAS = ('NeuroGNN en vez de nuestra red', 'las dos redes')
MEJORA_MINIMA, NIVEL = 0.02, 1 - 0.05 / len(CANDIDATAS)


def _entrenar(red, datos, aprende, valida, semilla, aviso):
    generador = torch.Generator().manual_seed(int(semilla))
    optimizador = torch.optim.Adam(red.parameters(), lr=AJUSTES['lr'], weight_decay=AJUSTES['weight_decay'])
    baja = torch.optim.lr_scheduler.CosineAnnealingLR(optimizador, T_max=AJUSTES['epocas_max'])
    parada, historial = ParadaTemprana(AJUSTES['paciencia']), []
    for epoca in range(1, AJUSTES['epocas_max'] + 1):
        inicio = time.perf_counter()
        perdida = una_epoca(red, datos, aprende, optimizador, AJUSTES['tamano_lote'], AJUSTES['reflejo'], generador)
        baja.step()
        valida_perdida = perdida_validacion(red, datos, valida)
        mejora = parada.actualizar(-valida_perdida, red, epoca)
        historial.append({'epoca': epoca, 'perdida': float(perdida), 'perdida_valida': float(valida_perdida), 'mejor': bool(mejora), 'segundos': time.perf_counter() - inicio})
        aviso(historial[-1])
        if parada.parar:
            break
    red.load_state_dict(parada.mejor_estado)
    return red.eval(), historial


def _un_pliegue(clips, lfft, k, dispositivo, aviso):
    fuera = (clips.pliegue != k).to_numpy()
    entreno = clips[fuera].reset_index(drop=True)
    entreno = entreno.assign(peso_clase=entreno.clase_tang.map(pesos_por_clase(entreno)))
    globales = estadisticos_globales(lfft[fuera])
    datos = datos_en_memoria(lfft[fuera], entreno, dispositivo, globales)
    valida = apartar_validacion(entreno, FRACCION_VALIDA, semilla=k)
    redes, historial = [], []
    for semilla in SEMILLAS:
        red = NG.crear(ARQUITECTURA, semilla, dispositivo, np.asarray(globales[1]))
        red, h = _entrenar(red, datos, np.flatnonzero(~valida), np.flatnonzero(valida), semilla, lambda f, s=semilla: aviso(k, s, f))
        redes.append(red)
        historial += [{**f, 'pliegue': int(k), 'semilla': int(semilla)} for f in h]
    return redes, globales, historial


def redes_de_los_pliegues(clips, lfft, dispositivo, carpeta, aviso=lambda k, s, f: None):
    """({pliegue: (redes, globales)}, historial, pliegues leídos de disco). Los pesos se guardan en float16."""
    carpeta.mkdir(parents=True, exist_ok=True)
    resultado, historiales, leidos = {}, [], 0
    for k in sorted(int(p) for p in clips.pliegue.unique()):
        codigo, ruta = huella('neurognn', ARQUITECTURA, AJUSTES, list(SEMILLAS), FRACCION_VALIDA, k, sorted(clips.crisis_id)), carpeta / f'neurognn_pliegue_{k}.pt'
        guardado = torch.load(ruta, map_location='cpu', weights_only=True) if ruta.exists() else {}
        if guardado.get('huella') == codigo:
            globales, historial, leidos = (guardado['media'].numpy(), guardado['desviacion'].numpy()), guardado['historial'], leidos + 1
        else:
            redes, globales, historial = _un_pliegue(clips, lfft, k, dispositivo, aviso)
            guardado = {'huella': codigo, 'media': torch.as_tensor(globales[0]), 'desviacion': torch.as_tensor(globales[1]), 'historial': historial,
                        'estados': [{n: v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu() for n, v in r.state_dict().items()} for r in redes]}
            torch.save(guardado, ruta)
        # Siempre se usan las redes tal como quedan guardadas: hoy y al volver a ejecutar salen las mismas notas
        redes = []
        for estado in guardado['estados']:
            red = NG.crear(ARQUITECTURA, 0, dispositivo, np.asarray(globales[1]))
            red.load_state_dict(estado)
            redes.append(red.eval())
        resultado[k] = (redes, globales)
        historiales += historial
    return resultado, pd.DataFrame(historiales), leidos


def examinar(redes, clips, lfft, dispositivo):
    """(n, 3): probabilidad de cada tipo, de la red que NO vio a ese paciente (media de sus semillas)."""
    p = np.full((len(clips), ARQUITECTURA['n_clases']), np.nan, np.float32)
    for k, (las_redes, globales) in redes.items():
        s = (clips.pliegue == k).to_numpy()
        datos = datos_en_memoria(lfft[s], clips[s].assign(peso_clase=1.0).reset_index(drop=True), dispositivo, globales)
        p[s] = np.mean([probabilidades(r, datos, np.arange(int(s.sum()))) for r in las_redes], axis=0)
    assert np.isfinite(p).all()
    return p


def juzgar(nuevas, antes):
    """(tabla, la elegida o None). Pasa si, en la media de la F1 de focales y generalizadas: a) sube al menos MEJORA_MINIMA con
    el clip del inicio; b) el intervalo queda por encima de 0; c) con los desplazados no empeora con claridad. Las ausencias
    no cambian: las decide el especialista de F05.18. Si pasan las dos, la que más sube."""
    def texto(d):
        return '{:+.3f} [{:+.3f}, {:+.3f}]'.format(*d).replace(',', ';').replace('.', ',').replace(';', ',')
    filas, sube = {}, {}
    for c in CANDIDATAS:
        d, p = (diferencia(nuevas[c][e], antes[e], NIVEL) for e in ('inicio', 'desplazados'))
        pasa = d[0] >= MEJORA_MINIMA and d[1] > 0 and p[2] >= 0
        filas[c] = {'a y b) clip del inicio': texto(d), 'c) desplazados': texto(p), 'pasa': bool(pasa)}
        if pasa:
            sube[c] = d[0]
    return pd.DataFrame(filas).T.rename_axis('candidata'), (max(sube, key=sube.get) if sube else None)
