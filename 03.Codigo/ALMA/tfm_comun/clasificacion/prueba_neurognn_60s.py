"""NeuroGNN con clips de 60 s junto a nuestra red de 12 s: entrenar, juzgar y mirar si la mejora es suerte (F05.23.TUSZ).

Motivo para cambiar: que cambie cómo se entrena NeuroGNN con 60 s, cómo se junta con el sistema, cuándo se acepta o cómo se
mira si una mejora es real.

Todo es igual que en F05.22.TUSZ (prueba_neurognn.py: red, ajustes, pliegues, pacientes de validación, pesos y semillas)
menos una cosa: cada clip dura 60 s en vez de 12. Así, si cambia la nota, es por la duración.
    redes_de_los_pliegues()   las entrena y las guarda pliegue a pliegue: si se corta, sigue por donde iba
    examinar()                a cada clip le contesta la red que no vio a su paciente, cada semilla por separado
    juzgar()                  la regla, fijada el 2026-12-21 ANTES de entrenar
    de_donde_sale()           ¿la mejora depende de un pliegue, de una semilla, de unos pocos pacientes o de la duración? (de_donde_sale.py)
"""

import time

import numpy as np
import pandas as pd
import torch

from tfm_comun.clasificacion import neurognn as NG
from tfm_comun.clasificacion import prueba_neurognn as PN
from tfm_comun.clasificacion.entreno_red import datos_en_memoria, perdida_validacion, probabilidades, una_epoca
from tfm_comun.clasificacion.de_donde_sale import de_donde_sale  # noqa: F401 (el notebook lo usa como P60.de_donde_sale)
from tfm_comun.clasificacion.juzgar_mejora import diferencia
from tfm_comun.clasificacion.pesos import pesos_por_clase
from tfm_comun.clasificacion.validacion_red import apartar_validacion, huella
from tfm_comun.red.clips.normalizar import estadisticos_globales
from tfm_comun.red.entreno.parada_temprana import ParadaTemprana

LARGO_S = 60
CANDIDATAS = ('NeuroGNN 60 s en vez de nuestra red', 'nuestra red 12 s + NeuroGNN 60 s')
GEMELA = {CANDIDATAS[0]: 'NeuroGNN en vez de nuestra red', CANDIDATAS[1]: 'las dos redes'}      # la misma mezcla con NeuroGNN de 12 s (F05.22)
MEJORA_MINIMA, NIVEL = 0.02, 1 - 0.05 / len(CANDIDATAS)
LOTE_EXAMEN = 64            # clips por lote al examinar. Con 60 s, los 512 de F05.22 piden 15 GB y no caben en una tarjeta de 12 GB.
                            # No cambia ninguna nota: cada clip se examina por su cuenta (comprobación 7)


def mezclas(p_xgb, p_red, p_neuro):
    """Las dos formas de juntarla con el sistema (las mismas que en F05.22). XGBoost siempre pesa la mitad."""
    return {CANDIDATAS[0]: (p_xgb + p_neuro) / 2, CANDIDATAS[1]: p_xgb / 2 + p_red / 4 + p_neuro / 4}


def con_60s(clips, tabla_60):
    """Los clips con los segundos con señal del clip de 60 s (lo que mira datos_en_memoria() para el relleno)."""
    assert np.array_equal(clips.crisis_id.to_numpy(str), tabla_60.crisis_id.to_numpy(str)), 'Los clips de 60 s no van en el orden de los de 12.'
    return clips.assign(segundos_validos=tabla_60.segundos_validos_60.to_numpy(float))


def _entrenar(red, datos, aprende, valida, semilla, aviso):
    """Como en F05.22 (prueba_neurognn._entrenar), con una sola diferencia: la validación se examina en lotes de LOTE_EXAMEN."""
    A = PN.AJUSTES
    generador = torch.Generator().manual_seed(int(semilla))
    optimizador = torch.optim.Adam(red.parameters(), lr=A['lr'], weight_decay=A['weight_decay'])
    baja = torch.optim.lr_scheduler.CosineAnnealingLR(optimizador, T_max=A['epocas_max'])
    parada, historial = ParadaTemprana(A['paciencia']), []
    for epoca in range(1, A['epocas_max'] + 1):
        inicio = time.perf_counter()
        perdida = una_epoca(red, datos, aprende, optimizador, A['tamano_lote'], A['reflejo'], generador)
        baja.step()
        valida_perdida = perdida_validacion(red, datos, valida, lote=LOTE_EXAMEN)
        mejora = parada.actualizar(-valida_perdida, red, epoca)
        historial.append({'epoca': epoca, 'perdida': float(perdida), 'perdida_valida': float(valida_perdida), 'mejor': bool(mejora), 'segundos': time.perf_counter() - inicio})
        aviso(historial[-1])
        if parada.parar:
            break
    red.load_state_dict(parada.mejor_estado)
    return red.eval(), historial


def _un_pliegue(clips, lfft, k, dispositivo, aviso):
    """Como en F05.22 (prueba_neurognn._un_pliegue), copiado aquí para no depender de una función interna de otro fichero."""
    fuera = (clips.pliegue != k).to_numpy()
    entreno = clips[fuera].reset_index(drop=True)
    entreno = entreno.assign(peso_clase=entreno.clase_tang.map(pesos_por_clase(entreno)))
    globales = estadisticos_globales(lfft[fuera])
    datos = datos_en_memoria(lfft[fuera], entreno, dispositivo, globales)
    valida = apartar_validacion(entreno, PN.FRACCION_VALIDA, semilla=k)
    redes, historial = [], []
    for semilla in PN.SEMILLAS:
        red = NG.crear(PN.ARQUITECTURA, semilla, dispositivo, np.asarray(globales[1]))
        red, h = _entrenar(red, datos, np.flatnonzero(~valida), np.flatnonzero(valida), semilla, lambda f, s=semilla: aviso(k, s, f))
        redes.append(red)
        historial += [{**f, 'pliegue': int(k), 'semilla': int(semilla)} for f in h]
    del datos
    if dispositivo.type == 'cuda':
        torch.cuda.empty_cache()
    return redes, globales, historial


def redes_de_los_pliegues(clips, lfft, dispositivo, carpeta, aviso=lambda k, s, f: None):
    """({pliegue: (redes, globales)}, historial, pliegues leídos de disco). Los pesos se guardan en float16.
    clips: con los segundos del clip de 60 s (con_60s()). La huella lleva LARGO_S: nunca se confunde con las redes de F05.22."""
    carpeta.mkdir(parents=True, exist_ok=True)
    resultado, historiales, leidos = {}, [], 0
    for k in sorted(int(p) for p in clips.pliegue.unique()):
        codigo = huella('neurognn', LARGO_S, PN.ARQUITECTURA, PN.AJUSTES, list(PN.SEMILLAS), PN.FRACCION_VALIDA, k, sorted(clips.crisis_id))
        ruta = carpeta / f'neurognn_60s_pliegue_{k}.pt'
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
            red = NG.crear(PN.ARQUITECTURA, 0, dispositivo, np.asarray(globales[1]))
            red.load_state_dict(estado)
            redes.append(red.eval())
        resultado[k] = (redes, globales)
        historiales += historial
    return resultado, pd.DataFrame(historiales), leidos


def examinar(redes, clips, lfft, dispositivo, lote=LOTE_EXAMEN):
    """(semillas, n, 3): probabilidad de cada tipo, de la red que NO vio a ese paciente, una capa por semilla.
    La media de las capas es la nota de NeuroGNN (como en F05.22)."""
    p = np.full((len(PN.SEMILLAS), len(clips), PN.ARQUITECTURA['n_clases']), np.nan, np.float32)
    for k, (las_redes, globales) in redes.items():
        s = np.flatnonzero((clips.pliegue == k).to_numpy())
        datos = datos_en_memoria(lfft[s], clips.iloc[s].assign(peso_clase=1.0).reset_index(drop=True), dispositivo, globales)
        for i, r in enumerate(las_redes):
            p[i, s] = probabilidades(r, datos, np.arange(len(s)), lote=lote)
        del datos
    assert np.isfinite(p).all()
    return p


def _texto(d):
    return '{:+.3f} [{:+.3f}, {:+.3f}]'.format(*d).replace(',', ';').replace('.', ',').replace(';', ',')


def juzgar(nuevas, antes, gemelas):
    """(tabla, la elegida o None). nuevas: {candidata: {'inicio', 'desplazados': notas}}; antes: igual, del sistema definitivo;
    gemelas: {candidata: notas del inicio} de la misma mezcla con la NeuroGNN de 12 s (F05.22).
    Pasa si cumple las cuatro: a) la media de la F1 de focales y generalizadas sube al menos MEJORA_MINIMA con el clip del inicio;
    b) el intervalo (NIVEL) queda por encima de 0; c) con los clips desplazados no empeora con claridad; d) gana a su gemela de
    12 s, para que la mejora venga de los 60 s y no de NeuroGNN sin más. Si pasan las dos, la que más sube."""
    filas, sube = {}, {}
    for c in CANDIDATAS:
        d, p = (diferencia(nuevas[c][e], antes[e], NIVEL) for e in ('inicio', 'desplazados'))
        g = diferencia(nuevas[c]['inicio'], gemelas[c], NIVEL)
        pasa = d[0] >= MEJORA_MINIMA and d[1] > 0 and p[2] >= 0 and g[0] > 0
        filas[c] = {'a y b) clip del inicio': _texto(d), 'c) desplazados': _texto(p), 'd) frente a su gemela de 12 s': _texto(g), 'pasa': bool(pasa)}
        if pasa:
            sube[c] = d[0]
    return pd.DataFrame(filas).T.rename_axis('candidata'), (max(sube, key=sube.get) if sube else None)
