"""
El examen en continuo CON SALTO (F04.06.TUSZ, desde el 2026-12-15): cada EDF entero, un clip de 12 s cada 2 s, con lo
normal del paciente, y la nota de cada modelo en el mismo paso. No se guarda ningún clip: solo las notas.

Motivo para cambiar: que cambie cómo se recorre un fichero entero o cómo se le pone nota.

Por qué así (y no como antes, clips de 12 s seguidos guardados en disco):
    - Con un clip cada 2 s hay 6 veces más clips: guardarlos ocuparía ~28 GB. Se calculan, se puntúan y se tiran.
    - La log-FFT es de cada SEGUNDO por separado (adaptador/log_fft.py). Si los clips empiezan en segundos enteros,
      el clip que empieza en t son los segundos t, t+1, ..., t+11 del fichero: basta con una FFT por segundo y
      "ventanas" sobre ella (como desde_doce.py en la rama de ausencias). Lo único que depende del clip entero es
      qué canales están "sin señal" (energía casi 0 en sus 12 s): se decide por ventana, igual que log_fft_clips().
      Se comprueba en cada fichero con los 3 primeros clips (diferencia con la cuenta del adaptador).
    - Lo normal del paciente (F02.05.TUSZ) se calcula aquí con la MISMA cuenta (fondo_paciente/calculo.py) a partir de
      esa misma FFT por segundo (trozos de 10 min, como lfft_segundos()). Así sirve también para los ficheros que no
      tenían fondo (los de pacientes sin crisis). Donde ya había fondo guardado, se comprueba que sale igual.

    EDF ──► limpio como F02.02 (16 canales) ──► FFT de cada segundo ──┬─► clips de 12 s cada 2 s ──► notas
                                                                     └─► lo normal (10 min anteriores) ─┘

Cada paciente se examina con modelos que NO lo vieron al aprender: los de su pliegue ('pliegues') y, si es de
🟡 dev, también los que aprendieron con 🔵 train ('dev').
En el examen final (F04.12.TUSZ, examenes_continuo=('eval',)), los de 🟢 eval se examinan con los modelos que
aprendieron con 🔵 train + 🟡 dev ('eval'); su pliegue no se usa.
"""

import json
import time

import numpy as np
import pandas as pd
import torch

from tfm_comun.adaptador.cortes import cortar
from tfm_comun.adaptador.log_fft import log_fft_clips, pasos_reales
from tfm_comun.adaptador.parametros import (AMPLITUD_MINIMA, ENERGIA_MINIMA, FRECUENCIA_MAX_HZ, FRECUENCIA_MIN_HZ,
                                            MIN_SEGUNDOS_CLIP)
from tfm_comun.deteccion.ausencias.senal import limpiar_edf
from tfm_comun.deteccion.continuo.parametros import CLIP_S, DESCARTE_INICIO_S, SALTO_S
from tfm_comun.deteccion.continuo.preparar import crisis_con_id, etiquetar
from tfm_comun.deteccion.escalera.medidas import medidas_de_fondo
from tfm_comun.deteccion.modelo_general import puntuar as puntuar_xgb
from tfm_comun.fondo_paciente import parametros as PF
from tfm_comun.fondo_paciente.calculo import fondo_causal
from tfm_comun.fondo_paciente.clips import fondo_de_clips
from tfm_comun.linea_base.medidas_clip import medidas_de_clips
from tfm_comun.red.clips.en_memoria import ClipsEnMemoria
from tfm_comun.red.general.parametros import LOTE_PUNTUAR
from tfm_comun.red.por_nino.entrenar import puntuar as puntuar_red
from tfm_comun.senal.remuestreo import FS_OBJETIVO

COLUMNAS_CLIPS = ['split', 'patient', 'session', 'file', 'pliegue', 'clip_desde_s', 'segundos_validos',
                  'segundos_crisis', 'clase', 'crisis_id', 'tipo', 'grupo', 'pico_uv', 'canales_validos',
                  'fondo_global']


# ---------------------------------------------------------------------------------------------------------------------
# 1) Qué pliegue examina a cada paciente
# ---------------------------------------------------------------------------------------------------------------------

def pliegue_de_pacientes(reparto, pacientes, n_pliegues):
    """{paciente: pliegue} de todos los pacientes que se recorren, y la lista de los que no estaban en el reparto.

    Los que están en el reparto de F02.06.TUSZ llevan su pliegue de F02.03.TUSZ. Los que no (pacientes sin crisis: no
    tienen clips ni entrenaron ningún modelo) se reparten por turno, en orden alfabético: cualquier pliegue es un
    examinador justo para ellos, y así cada pliegue recibe más o menos los mismos.
    """
    del_reparto = (reparto[reparto.split.isin(['train', 'dev'])].drop_duplicates('patient')
                   .set_index('patient').pliegue.dropna().astype(int).to_dict())
    fuera = sorted(set(pacientes) - set(del_reparto))
    asignado = {p: k % n_pliegues for k, p in enumerate(fuera)}
    return {**del_reparto, **asignado}, fuera


# ---------------------------------------------------------------------------------------------------------------------
# 2) Un fichero: FFT por segundo, clips cada 2 s y lo normal
# ---------------------------------------------------------------------------------------------------------------------

def cortes_salto(duracion_s, clip_s=CLIP_S, salto_s=SALTO_S, descarte_inicio_s=DESCARTE_INICIO_S,
                 min_segundos=MIN_SEGUNDOS_CLIP):
    """Dónde empieza cada clip de un fichero entero: uno cada salto_s, desde el primer múltiplo de salto_s que no toca
    el arranque del filtro, hasta el último clip completo. Un fichero más corto que un clip da un solo clip corto (si
    tiene al menos min_segundos). Lo que queda al final sin cubrir es siempre menos de salto_s.

    Devuelve: DataFrame con 'desde_s' y 'segundos_validos'.
    """
    inicio = float(np.ceil(descarte_inicio_s / salto_s - 1e-9) * salto_s)
    ultimo = duracion_s - clip_s
    if ultimo >= inicio - 1e-9:
        desde = np.arange(inicio, ultimo + 1e-9, salto_s)
        validos = np.full(len(desde), float(clip_s))
    elif duracion_s - inicio >= min_segundos - 1e-9:
        desde, validos = np.array([inicio]), np.array([round(duracion_s - inicio, 3)])
    else:
        desde, validos = np.empty(0), np.empty(0)
    return pd.DataFrame({'desde_s': np.round(desde, 3), 'segundos_validos': validos})


def por_segundo(senal, fs=FS_OBJETIVO, trozo_s=600):
    """La FFT de cada segundo del fichero, sin decidir aún qué canales están vacíos.

    Devuelve: (lfft, energia, pico): log10 de la amplitud (segundos, canales, 40) float32; energía de cada segundo y
    canal (segundos, canales) float64; y el valor absoluto más alto de cada segundo (segundos,) float32.
    Es la misma cuenta que adaptador/log_fft.log_fft_clips(), hecha UNA vez por segundo (a trozos de 10 min).
    """
    fs = int(round(fs))
    canales, n = senal.shape[0], senal.shape[1] // fs
    todas = np.fft.rfftfreq(fs, d=1 / fs)
    elegidas = (todas >= FRECUENCIA_MIN_HZ - 1e-9) & (todas <= FRECUENCIA_MAX_HZ + 1e-9)
    lfft = np.empty((n, canales, int(elegidas.sum())), dtype=np.float32)
    energia = np.empty((n, canales), dtype=np.float64)
    pico = np.empty(n, dtype=np.float32)
    for a in range(0, n, trozo_s):
        b = min(n, a + trozo_s)
        x = np.asarray(senal[:, a * fs:b * fs], dtype=np.float32).reshape(canales, b - a, fs)    # (canales, seg, fs)
        amplitud = np.abs(np.fft.rfft(x, axis=-1))[..., elegidas]
        lfft[a:b] = np.transpose(np.log10(np.maximum(amplitud, AMPLITUD_MINIMA)), (1, 0, 2))
        energia[a:b] = (x.astype(np.float64) ** 2).sum(axis=-1).T
        pico[a:b] = np.abs(x).max(axis=(0, 2))
    return lfft, energia, pico


def clips_de_segundos(lfft, energia, desde_s, segundos_validos, clip_s=CLIP_S):
    """Los clips (n, clip_s, canales, 40) float16 a partir de la FFT por segundo, como log_fft_clips():
    NaN en los segundos de relleno y en los canales sin señal en el clip (energía de sus segundos reales casi 0)."""
    inicio = np.round(np.asarray(desde_s, dtype=float)).astype(int)
    assert np.allclose(inicio, desde_s), 'Los clips tienen que empezar en segundos enteros.'
    pasos = int(clip_s)
    if len(inicio) == 0:
        return np.empty((0, pasos, lfft.shape[1], lfft.shape[2]), dtype=np.float16)
    indice = np.minimum(inicio[:, None] + np.arange(pasos)[None, :], len(lfft) - 1)            # (n, pasos)
    valido = np.arange(pasos)[None, :] < pasos_reales(segundos_validos)[:, None]               # (n, pasos)
    con_senal = np.where(valido[:, :, None], energia[indice], 0).sum(axis=1) > ENERGIA_MINIMA  # (n, canales)
    x = lfft[indice]                                                                          # (n, pasos, can, frec)
    x = np.where(valido[:, :, None, None] & con_senal[:, None, :, None], x, np.nan)
    return x.astype(np.float16)


def picos_de_segundos(pico, desde_s, segundos_validos, clip_s=CLIP_S):
    """El valor absoluto más alto (µV) de cada clip, con la resolución de 1 s (para marcar artefactos y planos)."""
    inicio = np.round(np.asarray(desde_s, dtype=float)).astype(int)
    if len(inicio) == 0:
        return np.empty(0, dtype=np.float32)
    indice = np.minimum(inicio[:, None] + np.arange(int(clip_s))[None, :], len(pico) - 1)
    valido = np.arange(int(clip_s))[None, :] < np.maximum(pasos_reales(segundos_validos), 1)[:, None]
    return np.where(valido, pico[indice], 0).max(axis=1)


def lfft_segundos_de(lfft, energia, trozo_s=600):
    """La log-FFT de cada segundo con canales vacíos decididos por trozos de 10 min: lo mismo que
    fondo_paciente/calculo.lfft_segundos() (F02.05.TUSZ), sin repetir la FFT. float16 (segundos, canales, 40)."""
    salida = np.empty(lfft.shape, dtype=np.float16)
    for a in range(0, len(lfft), trozo_s):
        b = min(len(lfft), a + trozo_s)
        con_senal = energia[a:b].sum(axis=0) > ENERGIA_MINIMA
        salida[a:b] = np.where(con_senal[None, :, None], lfft[a:b], np.nan)
    return salida


def preparar_fichero(f, pliegue, fondo_global, ruta_fondos_guardados=None, comprobar=3):
    """Un EDF entero -> (clips, lfft, fondo, crisis, ficha).

    Parámetros:
        f: una fila de preparar.ficheros_particion() (split, patient, session, file, ruta_edf).
        pliegue: el pliegue que examina al paciente. fondo_global: (16, 40) de F02.05.TUSZ.
        ruta_fondos_guardados: carpeta fondos/ de F02.05.TUSZ (para comparar con el fondo de antes, si lo hay).
        comprobar: cuántos clips del principio se rehacen con la cuenta del adaptador para comparar.
    Devuelve:
        clips: DataFrame con COLUMNAS_CLIPS (una fila por clip, en orden de tiempo).
        lfft: (clips, 12, 16, 40) float16. fondo: (clips, 16, 40) float16. crisis: las crisis del fichero.
        ficha: segundos, clips y las dos diferencias de comprobación (NaN si no se pudieron medir).
    """
    senal, canales_validos, _ = limpiar_edf(f.ruta_edf)
    duracion = senal.shape[1] / FS_OBJETIVO
    cortes = cortes_salto(duracion)
    # 1) La FFT de cada segundo y los clips
    lfft_s, energia, pico = por_segundo(senal)
    lfft = clips_de_segundos(lfft_s, energia, cortes.desde_s.to_numpy(), cortes.segundos_validos.to_numpy())
    dif_clips = np.nan
    if comprobar and len(cortes):
        muestra = cortes.head(comprobar)
        cuenta = log_fft_clips(cortar(senal, FS_OBJETIVO, muestra, CLIP_S), FS_OBJETIVO, muestra.segundos_validos)
        a, b = np.asarray(cuenta, np.float32), np.asarray(lfft[:len(muestra)], np.float32)
        mismos_huecos = bool((np.isnan(a) == np.isnan(b)).all())
        dif_clips = float(np.nanmax(np.abs(a - b))) if mismos_huecos and np.isfinite(a).any() else (0.0 if mismos_huecos else np.inf)
    # 2) Lo normal del paciente (la misma cuenta que F02.05.TUSZ)
    fondos, _ = fondo_causal(lfft_segundos_de(lfft_s, energia), 60 * PF.MINUTOS_FONDO, PF.PASO_FONDO_S,
                             PF.MIN_HISTORIA_S, PF.DESCARTE_INICIO_S, PF.SUBMUESTREO_S)
    fondo, usa_global = fondo_de_clips(fondos, cortes.desde_s.to_numpy(), PF.PASO_FONDO_S, fondo_global)
    dif_fondo = np.nan
    if ruta_fondos_guardados is not None:
        ruta = ruta_fondos_guardados / f.split / f'{f.file}.npy'
        if ruta.exists():
            antes = np.load(ruta).astype(np.float32)
            ahora = np.asarray(fondos, np.float32)
            if antes.shape == ahora.shape and np.isfinite(antes).any():
                dif_fondo = float(np.nanmax(np.abs(antes - ahora))) if (np.isnan(antes) == np.isnan(ahora)).all() else np.inf
            elif antes.shape != ahora.shape:
                dif_fondo = np.inf
    # 3) La tabla de clips con su etiqueta
    crisis = crisis_con_id(f.ruta_edf, f.file, f.split, f.patient)
    clips = pd.DataFrame({
        'split': f.split, 'patient': f.patient, 'session': f.session, 'file': f.file, 'pliegue': int(pliegue),
        'clip_desde_s': cortes.desde_s.to_numpy(), 'segundos_validos': cortes.segundos_validos.to_numpy(),
        'pico_uv': picos_de_segundos(pico, cortes.desde_s, cortes.segundos_validos),
        'canales_validos': canales_validos, 'fondo_global': usa_global,
    })
    clips = etiquetar(clips, crisis)[COLUMNAS_CLIPS]
    ficha = {'file': f.file, 'split': f.split, 'patient': f.patient, 'segundos': round(duracion, 1), 'clips': len(clips),
             'dif_clips': dif_clips, 'dif_fondo': dif_fondo}
    return clips, lfft, fondo, crisis, ficha


# ---------------------------------------------------------------------------------------------------------------------
# 3) Poner nota a los clips de un fichero con todos los modelos que le tocan
# ---------------------------------------------------------------------------------------------------------------------

def notas_clips(clips, lfft, fondo, examenes, modelos_xgb, redes, recetas_xgb, dispositivo, lote=LOTE_PUNTUAR):
    """La nota de cada modelo en cada clip de un fichero. Devuelve {f'nota_{modelo}_{examen}': array}.

    Parámetros:
        examenes: {examen del continuo: examen del modelo}, p. ej. {'pliegues': 'pliegue_3', 'dev': 'dev'}.
        modelos_xgb: {(examen del modelo, nombre): modelo XGBoost}. recetas_xgb: {nombre: {'fondo': bool, ...}}.
        redes: {(examen del modelo, peldaño): {'redes': [...], 'globales': (media, desv), 'entrada': 'eeg'|'eeg_y_fondo'}}.
    """
    salida = {}
    if len(clips) == 0:
        return salida
    # XGBoost: 160 medidas (+ 80 de la diferencia con lo normal), las mismas que en F04.02.TUSZ
    m_clip = medidas_de_clips(lfft, 'ninguna')
    m_fondo = medidas_de_fondo(lfft, fondo) if any(r['fondo'] for r in recetas_xgb.values()) else None
    for continuo, examen in examenes.items():
        for nombre, receta in recetas_xgb.items():
            x = np.concatenate([m_clip, m_fondo], axis=1) if receta['fondo'] else m_clip
            salida[f'nota_{nombre}_{continuo}'] = puntuar_xgb(modelos_xgb[(examen, nombre)], x).astype(np.float32)
    # Redes: la media de sus semillas, con la misma normalización y entrada que al aprender
    filas = clips.assign(peso=1.0, segundos=clips.segundos_validos)
    todas = np.arange(len(clips))
    with torch.no_grad():
        for continuo, examen in examenes.items():
            for (ex, peldano), r in redes.items():
                if ex != examen:
                    continue
                datos = ClipsEnMemoria(lfft, filas, 'ictal', 'global', dispositivo, en_dispositivo=False,
                                       globales=r['globales'], fondo=fondo if r['entrada'] == 'eeg_y_fondo' else None,
                                       entrada=r['entrada'])
                notas = [puntuar_red(red, datos, todas, lote) for red in r['redes']]
                salida[f'nota_{peldano}_{continuo}'] = np.mean(notas, axis=0).astype(np.float32)
    return salida


# ---------------------------------------------------------------------------------------------------------------------
# 4) Todos los pacientes, uno a uno, guardando cada uno (si se corta, se sigue por donde iba)
# ---------------------------------------------------------------------------------------------------------------------

def recorrer(ficheros, pliegue_de, carpeta, huella, modelos_xgb, redes, recetas_xgb, fondo_global, dispositivo,
             ruta_fondos_guardados=None, examenes_continuo=('pliegues', 'dev'), progreso=None, modelos_eval='eval'):
    """Recorre todos los ficheros, paciente a paciente, y guarda en `carpeta` las notas y las crisis de cada uno.

    Parámetros:
        ficheros: de preparar.ficheros_particion() (de 🔵 train y 🟡 dev). pliegue_de: de pliegue_de_pacientes().
        carpeta: donde se guarda cada paciente (pacientes/<paciente>.csv, _crisis.csv y _fichas.csv).
        huella: lo que define el examen (modelos, salto, fechas). Si no coincide con la guardada, se rehace todo.
        modelos_eval: con qué modelos se examina 🟢 eval: 'eval' (aprendieron con 🔵 train + 🟡 dev) o 'dev' (los de
            🟡 dev, que aprendieron solo con 🔵 train; tercera apertura de F04.12.TUSZ).
    Devuelve: (pacientes hechos ahora, pacientes leídos de antes, errores (DataFrame), minutos).
    """
    inicio = time.perf_counter()
    carpeta.mkdir(parents=True, exist_ok=True)
    ruta_huella = carpeta / 'huella.json'
    huella = json.loads(json.dumps(huella, default=str))
    vale = ruta_huella.exists() and json.loads(ruta_huella.read_text(encoding='utf-8')) == huella
    if not vale:
        for viejo in carpeta.glob('*.csv'):
            viejo.unlink()
        ruta_huella.write_text(json.dumps(huella, indent=4, ensure_ascii=False), encoding='utf-8')
    hechos, leidos, errores = 0, 0, []
    grupos = list(ficheros.groupby('patient', sort=True))
    for paciente, del_paciente in (grupos if progreso is None else progreso(grupos, desc='pacientes', unit='paciente')):
        ruta = carpeta / f'{paciente}.csv'
        if ruta.exists():
            leidos += 1
            continue
        k = int(pliegue_de[paciente])
        partes, partes_crisis, fichas = [], [], []
        for f in del_paciente.sort_values('file').itertuples(index=False):
            examenes = {'pliegues': f'pliegue_{k}'}
            if f.split == 'dev' and 'dev' in examenes_continuo:
                examenes['dev'] = 'dev'
            if f.split == 'eval' and 'eval' in examenes_continuo:
                examenes['eval'] = modelos_eval    # 🟢 eval: los modelos de 'eval' (🔵 train + 🟡 dev) o de 'dev'
            examenes = {c: e for c, e in examenes.items() if c in examenes_continuo}
            try:
                t0 = time.perf_counter()
                clips, lfft, fondo, crisis, ficha = preparar_fichero(f, k, fondo_global, ruta_fondos_guardados)
                notas = notas_clips(clips, lfft, fondo, examenes, modelos_xgb, redes, recetas_xgb, dispositivo)
                partes.append(clips.assign(**{c: np.round(v, 5) for c, v in notas.items()}))
                partes_crisis.append(crisis)
                fichas.append({**ficha, 'segundos_proceso': round(time.perf_counter() - t0, 2)})
            except Exception as error:                      # un EDF roto no para todo: se apunta y se sigue
                errores.append({'patient': paciente, 'file': f.file, 'error': f'{type(error).__name__}: {error}'})
        if partes:
            pd.concat(partes_crisis, ignore_index=True).to_csv(carpeta / f'{paciente}_crisis.csv', index=False)
            pd.DataFrame(fichas).to_csv(carpeta / f'{paciente}_fichas.csv', index=False)
            pd.concat(partes, ignore_index=True).to_csv(ruta, index=False)      # el último: marca el paciente como hecho
        hechos += 1
    return hechos, leidos, pd.DataFrame(errores, columns=['patient', 'file', 'error']), (time.perf_counter() - inicio) / 60


def leer_recorrido(carpeta, pacientes, progreso=None):
    """Junta lo guardado por recorrer(): (clips con notas, crisis, fichas) de los pacientes dados."""
    clips, crisis, fichas = [], [], []
    iterable = sorted(pacientes)
    for p in (iterable if progreso is None else progreso(iterable, desc='leer', unit='paciente', leave=False)):
        ruta = carpeta / f'{p}.csv'
        if not ruta.exists():
            continue
        clips.append(pd.read_csv(ruta, low_memory=False))
        if (carpeta / f'{p}_crisis.csv').exists():
            crisis.append(pd.read_csv(carpeta / f'{p}_crisis.csv'))
        fichas.append(pd.read_csv(carpeta / f'{p}_fichas.csv'))
    juntar = lambda partes: pd.concat(partes, ignore_index=True) if partes else pd.DataFrame()
    return juntar(clips), juntar(crisis), juntar(fichas)
