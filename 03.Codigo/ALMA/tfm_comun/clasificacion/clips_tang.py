"""Los clips de 12 s en el formato de Tang et al.: 19 electrodos, 200 Hz y log-FFT de cada segundo (F05.26.TUSZ).

Motivo para cambiar: que cambie cómo se leen o se preparan los clips para la red de Tang.

Nuestros modelos ven 16 canales bipolares (resta de dos electrodos vecinos), filtrados a 0,5-40 Hz. La red de Tang se
preentrenó con OTRA entrada, y para aprovechar lo que aprendió hay que dársela igual que a él:
    EDF ──► los 19 electrodos tal cual (con la referencia que traiga el fichero: AR o LE), en µV
        ──► de su frecuencia a 200 Hz ──► SIN filtrar ──► 12 trozos de 1 s ──► log |FFT| de 0 a 99 Hz ──► (12, 19, 100)
(data/resample_signals.py, data/data_utils.computeSliceMatrix y computeFFT de su repositorio). Lo único distinto: Tang
remuestrea el fichero entero con scipy.signal.resample y aquí se remuestrea solo el trozo que hace falta (con 2 s de margen
a cada lado) con resample_poly.

Cada clip empieza donde su clip de F05.08 (clip_desde_edf_s): la red de Tang ve los MISMOS 12 s que los demás modelos.
Si el fichero se acaba antes, los segundos que faltan no se cuentan (pasos), como hace Tang con su relleno.

ELECTRODOS QUE FALTAN: algunos EDF no traen FZ ni PZ (99 crisis de 7 pacientes). Tang descartaba esos ficheros; aquí se
rellena el electrodo del centro con la media de sus dos vecinos del mismo nivel (FZ = (F3 + F4) / 2, CZ = (C3 + C4) / 2,
PZ = (P3 + P4) / 2), para que la red de Tang se examine con las mismas crisis que el sistema. La tabla lo apunta (interpolados).
Se guarda en disco la log-FFT sin normalizar (unos 300 MB); se normaliza al usarla (tang_red.MEDIA_TANG y DESVIACION_TANG).
"""

import json
from fractions import Fraction

import numpy as np
import pandas as pd
from scipy.signal import resample_poly

from tfm_comun.clasificacion.tang_red import ELECTRODOS, FRECUENCIAS, FS_TANG, PASOS
from tfm_comun.dataset.tusz.edf import leer_edf

MARGEN_S = 2.0                     # segundos leídos de más a cada lado, para que el remuestreo no estropee los bordes
VECINOS = {'FZ': ('F3', 'F4'), 'CZ': ('C3', 'C4'), 'PZ': ('P3', 'P4')}   # si falta un electrodo del centro: la media de estos dos
RECETA = {'electrodos': list(ELECTRODOS), 'fs': FS_TANG, 'pasos': PASOS, 'frecuencias': FRECUENCIAS, 'filtro': 'ninguno',
          'unidades': 'µV', 'margen_s': MARGEN_S, 'empieza': 'clip_desde_edf_s de F05.08', 'si_falta': {k: list(v) for k, v in VECINOS.items()}}


def log_fft(senal):
    """(19, 12 × 200) en µV -> (12, 19, 100): log de la amplitud de la FFT de cada segundo (computeFFT de Tang, n = 200)."""
    trozos = senal.reshape(len(ELECTRODOS), PASOS, FS_TANG).transpose(1, 0, 2)          # (12, 19, 200)
    amplitud = np.abs(np.fft.fft(trozos, n=FS_TANG, axis=-1)[..., :FS_TANG // 2])
    amplitud[amplitud == 0.0] = 1e-8
    return np.log(amplitud)


def electrodos_de_tang(raw):
    """(19, muestras) en µV y en el orden de Tang, y la lista de electrodos rellenados con sus vecinos (VECINOS)."""
    hay = set(raw.ch_names)
    faltan = [e for e in ELECTRODOS if e not in hay]
    sin_arreglo = [e for e in faltan if e not in VECINOS or not set(VECINOS[e]) <= hay]
    if sin_arreglo:
        raise ValueError(f'faltan los electrodos {sin_arreglo} y no se pueden rellenar')
    presentes = [e for e in ELECTRODOS if e in hay]
    datos = dict(zip(presentes, raw.get_data(picks=presentes) * 1e6))                    # V -> µV
    for e in faltan:
        a, b = VECINOS[e]
        datos[e] = (datos[a] + datos[b]) / 2
    return np.stack([datos[e] for e in ELECTRODOS]), faltan


def clips_de_una_crisis(ruta_edf, desde_edf_s):
    """(log-FFT (n, 12, 19, 100), segundos con señal (n,), electrodos rellenados) de los clips de UNA crisis, en el formato de Tang."""
    desde_edf_s = np.asarray(desde_edf_s, float)
    raw = leer_edf(ruta_edf, max(0.0, desde_edf_s.min() - MARGEN_S), desde_edf_s.max() + PASOS + MARGEN_S)
    leido_desde, fs = raw.first_samp / raw.info['sfreq'], raw.info['sfreq']
    senal, rellenados = electrodos_de_tang(raw)
    if round(fs) != FS_TANG:
        f = Fraction(FS_TANG, int(round(fs)))
        senal = resample_poly(senal, f.numerator, f.denominator, axis=-1)
    largo = PASOS * FS_TANG
    salida, validos = np.zeros((len(desde_edf_s), PASOS, len(ELECTRODOS), FRECUENCIAS), np.float16), np.zeros(len(desde_edf_s))
    for i, desde in enumerate(desde_edf_s):
        a = int(round((desde - leido_desde) * FS_TANG))
        trozo = senal[:, max(a, 0):a + largo]
        validos[i] = trozo.shape[1] / FS_TANG
        if trozo.shape[1] < largo:
            trozo = np.pad(trozo, ((0, 0), (0, largo - trozo.shape[1])))
        salida[i] = log_fft(trozo).astype(np.float16)
    return salida, validos, rellenados


def pasos_con_senal(segundos_validos):
    """Cuántos de los 12 pasos tienen señal (como mínimo 1): lo que Tang llama seq_len."""
    return np.clip(np.ceil(np.asarray(segundos_validos, float) - 1e-6), 1, PASOS).astype(np.int64)


def leer_clips(clips, edf_de, progreso=lambda x, **k: x):
    """(log-FFT (len(clips), 12, 19, 100), tabla) en el orden de clips. tabla: crisis_id, segundos_validos, interpolados, error."""
    clips = clips.reset_index(drop=True)
    x = np.zeros((len(clips), PASOS, len(ELECTRODOS), FRECUENCIAS), np.float16)
    tabla = pd.DataFrame({'crisis_id': clips.crisis_id, 'segundos_validos': 0.0, 'interpolados': '', 'error': ''})
    for _, g in progreso(list(clips.groupby('crisis_original', sort=False)), desc='crisis'):
        try:
            lfft, validos, rellenados = clips_de_una_crisis(edf_de[g.file.iloc[0]], g.clip_desde_edf_s)
        except Exception as error:                                                # noqa: BLE001 (se apunta y se sigue)
            tabla.loc[g.index, 'error'] = f'{type(error).__name__}: {error}'[:200]
            continue
        x[g.index] = lfft
        tabla.loc[g.index, 'segundos_validos'] = validos
        tabla.loc[g.index, 'interpolados'] = ' '.join(rellenados)
    return x, tabla


def preparar(clips, edf_de, carpeta, progreso=lambda x, **k: x):
    """Como leer_clips(), pero la segunda vez lo lee de disco (si son los mismos clips y la misma receta). Devuelve (x, tabla, ya_estaban)."""
    rutas = {'x': carpeta / 'clips_tang_tusz.npy', 'tabla': carpeta / 'clips_tang_tusz.csv', 'origen': carpeta / 'origen_tang_tusz.json'}
    origen = {**RECETA, 'clips': int(len(clips))}
    if all(r.exists() for r in rutas.values()) and json.loads(rutas['origen'].read_text(encoding='utf-8')) == origen:
        tabla = pd.read_csv(rutas['tabla'], keep_default_na=False, na_values=[''])
        tabla[['interpolados', 'error']] = tabla[['interpolados', 'error']].fillna('')
        if np.array_equal(tabla.crisis_id.to_numpy(str), clips.crisis_id.to_numpy(str)):
            return np.load(rutas['x']), tabla, True
    x, tabla = leer_clips(clips, edf_de, progreso)
    carpeta.mkdir(parents=True, exist_ok=True)
    np.save(rutas['x'], x)
    tabla.to_csv(rutas['tabla'], index=False)
    rutas['origen'].write_text(json.dumps(origen, indent=4, ensure_ascii=False), encoding='utf-8')
    return x, tabla, False
