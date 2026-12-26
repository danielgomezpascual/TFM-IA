"""Crisis débiles en la clasificación (F05.15.TUSZ): lo que funcionó en la detección, aplicado al tipo de crisis.

Motivo para cambiar: que cambie cómo se enseñan o se examinan las crisis débiles al clasificar.

Dos ideas de la Fase 4, juntas y con sus mismos ajustes (fondo_paciente/):
    lo normal del paciente   el modelo ve el EEG y, además, en qué se diferencia de los 10 min anteriores (F02.05.TUSZ)
    copias debilitadas       de cada crisis con la que se aprende, una copia con el cambio sobre lo normal más pequeño
XGBoost pasa de 160 a 240 medidas. La red (la de red.py) pasa de 40 a 80 números por segundo y canal, y parte del
preentreno con entrada doble (F02.08). La receta, los pliegues, las semillas y los pesos de clase son los de F05.08.TUSZ.

Cómo se examinan (el modelo nunca ha visto a esos pacientes):
    inicio, desplazados    las crisis tal cual, como siempre
    debilitadas            las del inicio, con su cambio sobre lo normal multiplicado por FACTOR_EXAMEN. Es un examen
                           fabricado: se parece a las de aaaaafcf (🟢 eval), pero no son crisis débiles de verdad
    flojas de verdad       el tercio de las crisis del inicio, en cada clase, que menos se separa de lo normal
"""

import numpy as np
import pandas as pd
import torch

from tfm_comun.clasificacion.clases import clases_presentes
from tfm_comun.clasificacion.entreno_red import entrenar, probabilidades
from tfm_comun.clasificacion.modelos import crear, etiquetas
from tfm_comun.clasificacion.pesos import pesos_por_clase
from tfm_comun.clasificacion.red import RedDCRNNClasificacion, crear_red
from tfm_comun.clasificacion.validacion_red import apartar_validacion, huella
from tfm_comun.fondo_paciente import parametros as PF
from tfm_comun.fondo_paciente.clips import fondo_de_clips
from tfm_comun.fondo_paciente.debiles import con_copias_debilitadas, debilitar
from tfm_comun.linea_base.medidas_clip import medidas_de_clips
from tfm_comun.red.clips.en_memoria import ClipsEnMemoria
from tfm_comun.red.clips.normalizar import estadisticos_globales

FACTOR_EXAMEN = 0.5          # el examen fabricado: lo más flojo de lo que se enseña (0,5-0,7)
PARTE_FLOJAS = 1 / 3         # las flojas de verdad: el tercio que menos se separa de lo normal, en cada clase
N_FONDO = 80                 # medidas de la diferencia con lo normal: 5 bandas × 16 canales
ENTRADA = 'eeg_y_fondo'


# ---- Lo normal del paciente y cuánto destaca cada crisis --------------------------------------------------------

def normal_de_clips(filas, segundos_edf, carpeta_fondos, fondo_global, progreso=lambda x, **k: x):
    """(lo normal (n, 16, 40), ficheros sin fondo, cuántos clips usan el global). filas: con 'split' y 'file'."""
    filas, segundos = filas.reset_index(drop=True), np.asarray(segundos_edf, float)
    salida, faltan, globales = np.empty((len(filas), *fondo_global.shape), np.float16), [], 0
    for (split, fichero), g in progreso(filas.groupby(['split', 'file']), desc='Lo normal de cada paciente'):
        ruta = carpeta_fondos / split / f'{fichero}.npy'
        if not ruta.exists():
            faltan.append(fichero)
        fondos = np.load(ruta) if ruta.exists() else None
        salida[g.index], usa_global = fondo_de_clips(fondos, np.maximum(segundos[g.index], 0), PF.PASO_FONDO_S, fondo_global)
        globales += int(usa_global.sum())
    return salida, faltan, globales


def medidas_diferencia(lfft, normal):
    """Las 80 medidas de la diferencia con lo normal: el nivel de cada banda y canal (como F04.02.TUSZ)."""
    return medidas_de_clips(np.asarray(lfft, np.float32) - np.asarray(normal, np.float32)[:, None], 'ninguna')[:, :N_FONDO]


def medidas_240(lfft, normal):
    return np.concatenate([medidas_de_clips(lfft, 'ninguna'), medidas_diferencia(lfft, normal)], axis=1)


def cuanto_destaca(lfft, normal):
    """Por clip, cuántas veces sube sobre lo normal en la parte de la cabeza y la banda que más suben (percentil 90)."""
    return 10 ** np.nanpercentile(medidas_diferencia(lfft, normal), 90, axis=1)


def flojas_de_verdad(crisis, destaca):
    """Máscara: el tercio de cada clase que menos destaca. No mira lo que dice ningún modelo."""
    puesto = pd.Series(destaca, index=crisis.index).groupby(crisis.clase_tang).rank(pct=True, method='first')
    return (puesto <= PARTE_FLOJAS).to_numpy()


def debilitar_para_examen(filas, lfft, normal, factor=FACTOR_EXAMEN):
    """Las crisis del examen, debilitadas. Las tónicas y las demás que la Fase 4 no debilita se quedan igual."""
    f = np.where(filas.tipo.isin(PF.TIPOS_DEBILITAR), factor, 1.0).astype(np.float32)
    return debilitar(np.asarray(lfft, np.float32), np.asarray(normal, np.float32), f).astype(np.float16)


# ---- Aprender ------------------------------------------------------------------------------------------------------

def _con_copias(entreno, clase_peso):
    """Las filas que aprenden y, detrás, sus copias debilitadas. El peso de la crisis se reparte entre las dos."""
    filas = entreno.assign(clase='ictal', peso=entreno.clase_tang.map(clase_peso), segundos=entreno.segundos_validos.astype(float))
    return con_copias_debilitadas(filas)


def _xgboost(entreno, filas, lfft, normal, ajustes):
    copias = filas[filas.copia_debil]
    o = copias.origen.to_numpy()
    debiles = debilitar(np.asarray(lfft[o], np.float32), np.asarray(normal[o], np.float32), copias.factor_debil.to_numpy(np.float32))
    x = np.concatenate([medidas_240(lfft, normal), medidas_240(debiles, normal[o])])
    return crear('xgboost_medidas', ajustes).fit(x, etiquetas(filas), sample_weight=filas.peso.to_numpy())


def _datos(lfft, filas, normal, globales, dispositivo):
    datos = ClipsEnMemoria(lfft, filas, 'ictal', 'global', dispositivo, globales=globales, fondo=normal, entrada=ENTRADA)
    datos.y = torch.as_tensor(np.array(etiquetas(filas)), dtype=torch.long, device=datos.dispositivo)
    return datos


def _redes(entreno, filas, lfft, normal, k, arquitectura, ajustes, semillas, fraccion, codificador, dispositivo):
    globales = estadisticos_globales(lfft)
    datos = _datos(lfft, filas, normal, globales, dispositivo)
    valida = apartar_validacion(entreno, fraccion, semilla=k)                       # los mismos pacientes que en F05.08
    en_valida, original = valida[filas.origen.to_numpy()], ~filas.copia_debil.to_numpy()
    aprende, para = np.flatnonzero(~en_valida), np.flatnonzero(en_valida & original)      # se para mirando solo las de verdad
    redes, historiales = [], []
    for semilla in semillas:
        red = crear_red(arquitectura, semilla, dispositivo, codificador)
        red, historial = entrenar(red, datos, aprende, para, ajustes, semilla)
        redes.append(red)
        historiales.append(historial.assign(pliegue=int(k), semilla=semilla))
    return redes, globales, pd.concat(historiales, ignore_index=True)


def modelos_de_los_pliegues(clips, lfft, normal, arquitectura, ajustes_red, ajustes_xgb, semillas, fraccion, codificador, dispositivo,
                            carpeta, base_huella, reentrenar=False, progreso=lambda x, **k: x):
    """({pliegue: {'xgboost', 'redes', 'globales'}}, historial, leídos). Cada pliegue se guarda al acabar: se puede cortar y seguir."""
    carpeta.mkdir(parents=True, exist_ok=True)
    arquitectura = {**arquitectura, 'n_frecuencias': 2 * lfft.shape[-1]}
    modelos, historiales, leidos = {}, [], 0
    for k in progreso(sorted(int(p) for p in clips.pliegue.unique()), desc='pliegues'):
        fuera = (clips.pliegue != k).to_numpy()
        entreno, x, n = clips[fuera].reset_index(drop=True), lfft[fuera], normal[fuera]
        filas = _con_copias(entreno, pesos_por_clase(entreno))
        codigo = huella(base_huella, arquitectura, ajustes_red, list(semillas), fraccion, PF.FACTOR_DEBIL, PF.TIPOS_DEBILITAR, k,
                        sorted(clips.crisis_id), round(float(np.nansum(normal.astype(np.float64))), 2))
        ruta = carpeta / f'redes_pliegue_{k}.pt'
        guardado = torch.load(ruta, map_location='cpu', weights_only=True) if ruta.exists() and not reentrenar else {}
        if guardado.get('huella') == codigo:
            redes = []
            for estado in guardado['estados']:
                red = RedDCRNNClasificacion(**arquitectura).to(dispositivo)
                red.load_state_dict(estado)
                redes.append(red.eval())
            globales, historial, leidos = (guardado['media'].numpy(), guardado['desviacion'].numpy()), pd.DataFrame(guardado['historial']), leidos + 1
        else:
            redes, globales, historial = _redes(entreno, filas, x, n, k, arquitectura, ajustes_red, semillas, fraccion, codificador, dispositivo)
            torch.save({'huella': codigo, 'estados': [{c: v.detach().cpu() for c, v in red.state_dict().items()} for red in redes],
                        'media': torch.as_tensor(globales[0]), 'desviacion': torch.as_tensor(globales[1]),
                        'historial': [{c: (v.item() if hasattr(v, 'item') else v) for c, v in f.items()} for f in historial.to_dict('records')]}, ruta)
        modelos[k] = {'xgboost': _xgboost(entreno, filas, x, n, ajustes_xgb), 'redes': redes, 'globales': globales,
                      'pacientes': set(entreno.patient), 'copias': int(filas.copia_debil.sum())}
        historiales.append(historial)
    return modelos, pd.concat(historiales, ignore_index=True), leidos


# ---- Examinar ------------------------------------------------------------------------------------------------------

def examinar(modelos, filas, lfft, normal, dispositivo):
    """(probabilidades de XGBoost, de la red): a cada clip lo examina el modelo que NO vio a su paciente."""
    filas = filas.reset_index(drop=True)
    p_xgb = np.full((len(filas), len(clases_presentes(filas.clase_tang))), np.nan, np.float32)
    p_red = p_xgb.copy()
    for k, m in modelos.items():
        s = (filas.pliegue == k).to_numpy()
        if not s.any():
            continue
        p_xgb[s] = m['xgboost'].predict_proba(medidas_240(lfft[s], normal[s]))
        suyas = filas[s].reset_index(drop=True).assign(clase='ictal', peso=1.0, segundos=lambda d: d.segundos_validos.astype(float))
        datos = _datos(lfft[s], suyas, normal[s], m['globales'], dispositivo)
        p_red[s] = np.mean([probabilidades(red, datos, np.arange(int(s.sum()))) for red in m['redes']], axis=0)
    return p_xgb, p_red
