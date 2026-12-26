"""
La firma de punta-onda: ¿hay un ritmo de ~3 Hz en todos los canales a la vez? (F00.02.TUSZ, desde el 2026-12-16).

Motivo para cambiar: que cambie cómo se mide la firma de punta-onda segundo a segundo o cómo se convierte en eventos.

En sencillo: una ausencia es una "punta-onda" de unos 3 Hz que aparece de golpe en TODA la cabeza. Se mide cada segundo
de EEG, sin ningún modelo, con tres preguntas de menos a más exigente:
    1. ENERGÍA: ¿la energía de 2-4 Hz es mucho mayor que lo normal de esa persona en ese rato, en muchos canales?
       (es la regla de las descargas dudosas de la rama de ausencias, deteccion/ausencias/dudosos.py)
    2. PICO: ¿en cada canal, el punto más alto del espectro (1-20 Hz) está en 2-4 Hz? Un artefacto suele tener energía
       en todas las frecuencias; una ausencia, sobre todo a 3 Hz.
    3. SINCRONÍA: ¿las ondas de 2-4 Hz suben y bajan A LA VEZ en todos los canales? (como una orquesta tocando a
       compás). Se mide con el "phase locking value" (PLV) medio entre cada pareja de canales dentro del segundo: 1 =
       perfectamente a la vez, 0 = cada uno a su aire. Un desfase fijo (p. ej. un canal invertido por el montaje
       bipolar) no lo baja: lo que cuenta es que vayan juntos.
Un EVENTO es un tramo de al menos D segundos seguidos con la firma.

    medidas_por_segundo() -> las tres medidas de cada segundo de una señal (16 canales, 256 Hz).
    medir_fichero()        -> lo mismo leyendo un EDF (limpio como F02.02, sin los primeros segundos).
    guardar_paciente() / leer_medidas() -> guardarlas por paciente (si se corta, se sigue por donde iba).
    con_firma()            -> qué segundos cumplen cada firma.
    eventos()              -> los tramos de al menos D segundos seguidos.

Nota: aquí la sincronía se mide con un filtro que mira también un poco "hacia delante" (sosfiltfilt): para MEDIR si la
idea funciona vale; un vigilante de verdad lo haría con un filtro causal (solo pasado).
"""

import json

import numpy as np
import pandas as pd
from scipy.signal import butter, hilbert, sosfiltfilt

from tfm_comun.deteccion.ausencias.senal import limpiar_edf
from tfm_comun.deteccion.continuo import parametros as P
from tfm_comun.senal.remuestreo import FS_OBJETIVO

MEDIDAS = ('energia', 'pico', 'sincronia')


def medidas_por_segundo(senal, fs=FS_OBJETIVO, trozo_s=600, margen_s=20):
    """Las tres medidas de cada segundo: dict {'energia', 'pico', 'sincronia'} con un array (segundos,) cada una.

    energia: parte de los canales con señal cuya energía de 2-4 Hz es ≥ RAZON veces su mediana del minuto de alrededor.
    pico: parte de los canales con señal cuyo pico del espectro (1-20 Hz) cae en 2-4 Hz.
    sincronia: PLV medio entre las parejas de canales con señal, en 2-4 Hz.
    Se calcula en trozos de trozo_s segundos (con margen_s de más a cada lado para el filtro), para no llenar la memoria
    con los ficheros de horas.
    """
    senal = np.asarray(senal, dtype=np.float32)
    fs = int(fs)
    n = senal.shape[1] // fs
    if n == 0:
        return {m: np.zeros(0, np.float32) for m in MEDIDAS}
    con_senal = np.abs(senal[:, :n * fs]).sum(axis=1) > 0
    if con_senal.sum() < 2:
        return {m: np.zeros(n, np.float32) for m in MEDIDAS}
    x = senal[con_senal, :n * fs]
    c = x.shape[0]
    f = np.fft.rfftfreq(fs, d=1 / fs)
    en_banda = (f >= P.FIRMA_BANDA_HZ[0]) & (f <= P.FIRMA_BANDA_HZ[1])
    en_espectro = (f >= P.FIRMA_ESPECTRO_HZ[0]) & (f <= P.FIRMA_ESPECTRO_HZ[1])
    sos = butter(4, P.FIRMA_BANDA_HZ, btype='bandpass', fs=fs, output='sos')
    fuera_diagonal = ~np.eye(c, dtype=bool)
    banda = np.empty((c, n), np.float32)
    pico = np.empty(n, np.float32)
    sincronia = np.empty(n, np.float32)
    for a in range(0, n, trozo_s):
        b = min(n, a + trozo_s)
        # 1) Espectro de cada segundo y canal (FFT de 1 s: 1 Hz por punto, como el adaptador)
        potencia = np.abs(np.fft.rfft(x[:, a * fs:b * fs].reshape(c, b - a, fs), axis=-1)) ** 2
        banda[:, a:b] = potencia[..., en_banda].mean(axis=-1)
        # 2) PICO: el máximo del espectro entre 1 y 20 Hz, ¿en 2-4 Hz?
        f_pico = f[en_espectro][np.argmax(potencia[..., en_espectro], axis=-1)]
        pico[a:b] = ((f_pico >= P.FIRMA_BANDA_HZ[0]) & (f_pico <= P.FIRMA_BANDA_HZ[1])).mean(axis=0)
        # 3) SINCRONÍA: fase de la onda de 2-4 Hz de cada canal (con margen para el filtro) y PLV medio entre parejas
        a0, b0 = max(0, a - margen_s), min(n, b + margen_s)
        fase = np.angle(hilbert(sosfiltfilt(sos, x[:, a0 * fs:b0 * fs], axis=-1), axis=-1))
        fase = fase[:, (a - a0) * fs:(a - a0 + b - a) * fs]
        e = np.exp(1j * fase).astype(np.complex64).reshape(c, b - a, fs)
        plv = np.abs(np.einsum('csk,dsk->scd', e, np.conj(e)) / fs)                      # (segundos, c, c)
        sincronia[a:b] = plv[:, fuera_diagonal].mean(axis=1)
    # 4) ENERGÍA: frente a la mediana del minuto de antes y el de después (en todo el fichero)
    fondo = (pd.DataFrame(banda.T).rolling(2 * P.FIRMA_VENTANA_FONDO_S + 1, center=True, min_periods=min(20, n))
             .median().to_numpy().T)
    energia = (banda >= P.FIRMA_RAZON_FONDO * np.maximum(fondo, 1e-12)).mean(axis=0)
    return {'energia': energia.astype(np.float32), 'pico': pico, 'sincronia': sincronia}


def medir_fichero(ruta_edf, descarte_inicio_s=P.DESCARTE_INICIO_S):
    """Las medidas de un EDF entero (limpio como F02.02), sin los primeros descarte_inicio_s segundos.

    Devuelve: (medidas, desde_s): el dict de medidas_por_segundo() y el segundo del fichero en que empieza la primera.
    """
    senal, _, _ = limpiar_edf(ruta_edf)
    desde = int(np.ceil(descarte_inicio_s))
    return medidas_por_segundo(senal[:, desde * FS_OBJETIVO:]), desde


def guardar_paciente(ruta, por_fichero):
    """Guarda las medidas de un paciente: {fichero: (medidas, desde_s)} -> un .npz (float16) + .json con los desfases."""
    ruta.parent.mkdir(parents=True, exist_ok=True)
    arrays = {f'{f}|{m}': v[0][m].astype(np.float16) for f, v in por_fichero.items() for m in MEDIDAS}
    np.savez_compressed(ruta.with_suffix('.npz'), **arrays)
    ruta.with_suffix('.json').write_text(json.dumps({f: v[1] for f, v in por_fichero.items()}), encoding='utf-8')


def leer_medidas(carpeta):
    """Todas las medidas guardadas: DataFrame con una fila por segundo (file, segundo_s, energia, pico, sincronia)."""
    partes = []
    for npz in sorted(carpeta.glob('*.npz')):
        desfases = json.loads(npz.with_suffix('.json').read_text(encoding='utf-8'))
        datos = np.load(npz)
        for f, desde in desfases.items():
            n = len(datos[f'{f}|energia'])
            partes.append(pd.DataFrame({'file': f, 'segundo_s': desde + np.arange(n, dtype=np.int32),
                                        **{m: datos[f'{f}|{m}'].astype(np.float32) for m in MEDIDAS}}))
    if not partes:
        return pd.DataFrame(columns=['file', 'segundo_s', *MEDIDAS])
    todas = pd.concat(partes, ignore_index=True)
    todas['file'] = todas.file.astype('category')        # millones de filas: el nombre del fichero, una sola vez
    return todas


def con_firma(segundos, firma, umbral_sincronia):
    """Máscara de los segundos que cumplen la firma ('energia', 'energia_pico' o 'energia_pico_sinc')."""
    m = segundos.energia.to_numpy() >= P.FIRMA_FRACCION_CANALES
    if firma in ('energia_pico', 'energia_pico_sinc'):
        m &= segundos.pico.to_numpy() >= P.FIRMA_FRACCION_CANALES
    if firma == 'energia_pico_sinc':
        m &= segundos.sincronia.to_numpy() >= umbral_sincronia
    return m


def eventos(segundos, mascara, duracion_s):
    """Los eventos: tramos de al menos duracion_s segundos seguidos con la firma, en cada fichero.

    segundos: leer_medidas() en orden de fichero y segundo. Devuelve DataFrame (file, inicio_s, fin_s).
    Todo con arrays (sin recorrer segundo a segundo): un tramo empieza donde la firma se enciende, cambia el fichero
    o hay un salto en el tiempo.
    """
    m = np.asarray(mascara, dtype=bool)
    if not m.any():
        return pd.DataFrame(columns=['file', 'inicio_s', 'fin_s'])
    codigo = pd.factorize(segundos.file)[0]
    t = segundos.segundo_s.to_numpy(np.int64)
    sigue = np.r_[False, m[:-1] & (codigo[1:] == codigo[:-1]) & (t[1:] - t[:-1] == 1)]
    empieza = m & ~sigue
    tramo = np.cumsum(empieza)[m]                       # a qué tramo pertenece cada segundo con firma
    largo = np.bincount(tramo)[1:]
    primero = np.flatnonzero(empieza)
    vale = largo >= duracion_s
    a = primero[vale]
    return pd.DataFrame({'file': np.asarray(segundos.file)[a], 'inicio_s': t[a].astype(float),
                         'fin_s': (t[a] + largo[vale]).astype(float)})


def alarmas_firma(segundos, mascara, duracion_s, fusion_s):
    """Las alarmas de la firma, con el formato de alarmas.alarmas(): (file, inicio_s, fin_s, aviso_s).

    Una alarma salta cuando la firma lleva duracion_s segundos seguidos (aviso_s = inicio_s + duracion_s) y dura lo que
    dure el evento. Con fusion_s > 0, dos del mismo fichero a menos de fusion_s se juntan (como en alarmas()).
    """
    ev = eventos(segundos, mascara, duracion_s)
    if ev.empty:
        return pd.DataFrame(columns=['file', 'inicio_s', 'fin_s', 'aviso_s'])
    ev = ev.assign(file=ev.file.astype(str), aviso_s=ev.inicio_s + duracion_s).sort_values(['file', 'inicio_s'])
    if fusion_s > 0:
        fichero = ev.file.to_numpy()
        fin_previo = ev.fin_s.groupby(fichero).cummax().shift(1).to_numpy()
        junta = np.r_[False, fichero[1:] == fichero[:-1]] & (ev.inicio_s.to_numpy() - fin_previo < fusion_s)
        grupo = np.cumsum(~junta)
        ev = ev.groupby(grupo).agg(file=('file', 'first'), inicio_s=('inicio_s', 'min'), fin_s=('fin_s', 'max'),
                                   aviso_s=('aviso_s', 'min'))
    return ev.reset_index(drop=True)[['file', 'inicio_s', 'fin_s', 'aviso_s']]


def contar(ev, crisis, horas, tipo_ausencias):
    """Cuántas ausencias ve un conjunto de eventos y cuántos eventos caen fuera de las crisis (cada 24 h).

    Un evento "ve" una crisis si se solapan (any-overlap, como las alarmas). Devuelve un dict.
    """
    cruce = crisis[['file', 'crisis_id', 'tipo', 'patient', 'inicio_s', 'fin_s']].merge(
        ev.reset_index().rename(columns={'index': 'evento'}), on='file', suffixes=('', '_ev'))
    cruce = cruce[(cruce.inicio_s_ev < cruce.fin_s) & (cruce.fin_s_ev > cruce.inicio_s)]
    vistas = set(cruce.crisis_id)
    absz = crisis[crisis.tipo == tipo_ausencias]
    otras = crisis[crisis.tipo != tipo_ausencias]
    fuera = len(ev) - cruce.evento.nunique()
    return {'eventos': len(ev), 'ausencias_vistas': int(absz.crisis_id.isin(vistas).sum()), 'ausencias': len(absz),
            'pacientes_absz_con_alguna': int(absz[absz.crisis_id.isin(vistas)].patient.nunique()),
            'otras_crisis_tocadas': int(otras.crisis_id.isin(vistas).sum()), 'otras_crisis': len(otras),
            'eventos_fuera': int(fuera), 'eventos_fuera_24h': fuera / horas * 24 if horas > 0 else np.nan}
