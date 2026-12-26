"""La nota de SeizureTransformer en cada clip de 12 s de todo el EEG, de dos formas.

Motivo para cambiar: que cambie cómo se pasa de una nota por muestra a una nota por clip.

    como sus autores   ventanas de 60 s seguidas y escala con la grabación entera. Ve el futuro: solo vale para comparar.
    hacia atrás        cada 4 s, los últimos 60 s y la escala con lo grabado hasta ahí. Es como avisaría de verdad.

La nota de un clip es la de su mejor trozo de 2 s. Se guarda como logit (0 = 50 %): así no se amontonan en 0 y en 1.
"""

import json
import time

import numpy as np
import pandas as pd
import torch
from scipy.ndimage import binary_closing, binary_opening, label

from tfm_comun.deteccion.continuo.alarmas import ReferenciaRangos, rango_propio
from tfm_comun.deteccion.continuo.parametros import CLIP_S
from tfm_comun.deteccion.externa import parametros as P
from tfm_comun.deteccion.externa.entrada import MUESTRAS, escala_entera, escala_hasta, escalar, leer_electrodos
from tfm_comun.senal.remuestreo import FS_OBJETIVO as FS

BLOQUE = P.BLOQUE_S * FS
COLUMNAS_EVENTOS = ['file', 'inicio_s', 'fin_s', 'aviso_s']


@torch.inference_mode()
def pasar(red, filtros, ventanas, dispositivo, rapido=True):
    """Los logits (ventanas × muestras) de un lote ya escalado."""
    x = filtros(torch.from_numpy(ventanas).to(dispositivo))
    with torch.autocast('cuda', dtype=torch.float16, enabled=rapido and dispositivo.type == 'cuda'):
        y = red(x)
    return y.float()


def como_autores(x, red, filtros, dispositivo, rapido=True):
    """Un logit por muestra de todo el fichero. x: entrada.leer_electrodos()[0]."""
    z = escalar(x, *escala_entera(x))
    n = int(np.ceil(x.shape[1] / MUESTRAS))
    z = np.pad(z, ((0, 0), (0, n * MUESTRAS - x.shape[1]))).reshape(len(z), n, MUESTRAS).transpose(1, 0, 2)
    y = [pasar(red, filtros, z[i:i + P.LOTE].copy(), dispositivo, rapido).cpu().numpy() for i in range(0, n, P.LOTE)]
    return np.concatenate(y).reshape(-1)[:x.shape[1]]


def hacia_atras(x, red, filtros, dispositivo, rapido=True):
    """(momentos en s, nota): cada PASO_ATRAS_S, la nota de los últimos 12 s sin ver nada de lo que viene después."""
    momentos = np.arange(int(np.ceil(CLIP_S / P.PASO_ATRAS_S)) * P.PASO_ATRAS_S, x.shape[1] / FS + 1e-9, P.PASO_ATRAS_S)
    if len(momentos) == 0:
        return momentos, np.empty(0, np.float32)
    fin = np.round(momentos * FS).astype(int)
    media, desviacion = escala_hasta(x, fin)
    notas = []
    for i in range(0, len(fin), P.LOTE):
        lote = np.zeros((len(fin[i:i + P.LOTE]), len(x), MUESTRAS), np.float32)
        ultimas = []
        for j, f in enumerate(fin[i:i + P.LOTE]):
            a = max(0, f - MUESTRAS)                          # en el primer minuto faltan datos: ceros al final
            lote[j, :, :f - a] = escalar(x[:, a:f], media[i + j], desviacion[i + j])
            ultimas.append(f - a)
        y = pasar(red, filtros, lote, dispositivo, rapido)
        cola = torch.stack([y[j, u - int(CLIP_S * FS):u] for j, u in enumerate(ultimas)])
        notas.append(cola.reshape(len(cola), -1, BLOQUE).mean(2).amax(1).cpu().numpy())
    return momentos, np.concatenate(notas)


def notas_de_clips(clips, logits, momentos, atras):
    """Las dos notas de los clips de UN fichero (clip_desde_s, segundos_validos)."""
    desde, validos = clips.clip_desde_s.to_numpy(float), clips.segundos_validos.to_numpy(float)
    n = len(logits) // BLOQUE
    trozos = logits[:n * BLOQUE].reshape(n, BLOQUE).mean(1)
    a = np.round(desde / P.BLOQUE_S).astype(int)
    b = np.maximum(np.floor((desde + validos) / P.BLOQUE_S + 1e-6).astype(int), a + 1)
    autores = [trozos[i:j].max() if i < n else np.nan for i, j in zip(a, b)]
    ultimo = np.searchsorted(momentos, desde + validos + 1e-6, side='right') - 1     # la última ventana ya acabada
    assert (ultimo >= 0).all(), 'Algún clip acaba antes de la primera ventana.'
    return pd.DataFrame({'clip_desde_s': clips.clip_desde_s.to_numpy(), 'st_autores': autores, 'st_atras': atras[ultimo]})


def crisis_autores(logits, fichero):
    """Las crisis que marcaría la regla de sus autores (umbral 0,8, limpieza y al menos 2 s)."""
    limpia = np.ones(P.MUESTRAS_LIMPIEZA)
    arriba = logits > np.log(P.UMBRAL_AUTORES / (1 - P.UMBRAL_AUTORES))
    grupos, n = label(binary_closing(binary_opening(arriba, limpia), limpia))
    if n == 0:
        return pd.DataFrame(columns=COLUMNAS_EVENTOS)
    cambia = np.flatnonzero(np.diff(np.r_[0, grupos > 0, 0].astype(int)))
    t = pd.DataFrame({'file': fichero, 'inicio_s': cambia[::2] / FS, 'fin_s': cambia[1::2] / FS})
    t = t[t.fin_s - t.inicio_s >= P.MIN_CRISIS_S]
    return t.assign(aviso_s=t.inicio_s)[COLUMNAS_EVENTOS]


def recorrer(ficheros, clips, red, filtros, dispositivo, carpeta, huella, progreso=None):
    """Todo el EEG, paciente a paciente. Si se corta, sigue por donde iba. Deja <paciente>.csv y <paciente>_eventos.csv.

    ficheros: con 'patient', 'file' y 'ruta_edf'. clips: con 'file', 'clip_desde_s' y 'segundos_validos'.
    Devuelve: (errores, minutos).
    """
    carpeta.mkdir(parents=True, exist_ok=True)
    ruta_huella, inicio, errores = carpeta / 'huella.json', time.perf_counter(), []
    if not (ruta_huella.exists() and json.loads(ruta_huella.read_text(encoding='utf-8')) == huella):
        for viejo in carpeta.glob('*.csv'):
            viejo.unlink()
        ruta_huella.write_text(json.dumps(huella, indent=4, ensure_ascii=False), encoding='utf-8')
    clips_de = dict(list(clips.groupby('file')))
    grupos = list(ficheros.groupby('patient', sort=True))
    for paciente, g in (grupos if progreso is None else progreso(grupos, desc='pacientes', unit='paciente')):
        if (carpeta / f'{paciente}.csv').exists():
            continue
        try:
            notas, eventos = [], []
            for f in g.sort_values('file').itertuples(index=False):
                x, faltan = leer_electrodos(f.ruta_edf)
                logits = como_autores(x, red, filtros, dispositivo)
                notas.append(notas_de_clips(clips_de[f.file], logits, *hacia_atras(x, red, filtros, dispositivo)).assign(file=f.file, faltan=len(faltan)))
                eventos.append(crisis_autores(logits, f.file))
            pd.concat(eventos, ignore_index=True).to_csv(carpeta / f'{paciente}_eventos.csv', index=False)
            pd.concat(notas, ignore_index=True).to_csv(carpeta / f'{paciente}.csv', index=False)     # el último: lo marca como hecho
        except Exception as error:                            # uno que falla no para el resto: se apunta y se reintenta otra vez
            errores.append({'patient': paciente, 'error': f'{type(error).__name__}: {error}'})
    return pd.DataFrame(errores, columns=['patient', 'error']), (time.perf_counter() - inicio) / 60


def leer_notas(carpeta, pacientes):
    """(notas, crisis según sus autores) de esos pacientes."""
    leer = lambda fin: pd.concat([pd.read_csv(carpeta / f'{p}{fin}.csv', dtype={'file': str}) for p in sorted(pacientes)], ignore_index=True)
    return leer(''), leer('_eventos')


def mezcla_varios(notas, pesos=P.PESOS_MEZCLA):
    """La mezcla de siempre (media de rangos, liston.nota_examen) con más de dos modelos."""
    return rango_propio(sum(p * ReferenciaRangos(n).rango(n) for p, n in zip(pesos, notas)))
