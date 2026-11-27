"""
Leer un TRAMO de tiempo de un paciente de 🧒 CHB-MIT aunque ocupe varios EDF (y los huecos entre ellos).

Motivo para cambiar: que cambie cómo se junta la señal de varios ficheros o qué canales se devuelven.

Por qué hace falta: en CHB-MIT cada EDF dura ~1 h y entre uno y otro suele haber unos segundos (a veces horas)
sin grabar. El ⏳ preictal de 30 min de una crisis empieza muchas veces en el fichero ANTERIOR, así que para
verlo (F01.03v.CHB) o cortarlo en ventanas (Fase 2) hay que leer de varios ficheros y dejar los huecos marcados.

El tiempo es el de la LÍNEA DE TIEMPO DEL PACIENTE (segundos desde el inicio de su primer fichero), el de
las columnas t_inicio_s / t_fin_s de las tablas de F01.01.CHB (edfs_chbmit.csv, crisis_chbmit.csv).

Los huecos se rellenan con NaN (no con ceros): así no se confunden con señal plana y cualquier cálculo que
los toque sale NaN, que es lo honesto.
"""

import mne
import numpy as np

from tfm_comun.dataset.chbmit.canales import CANALES_COMUNES_CHBMIT, ERRATAS_NOMBRE, limpiar_nombre_canal, tipo_canal
from tfm_comun.dataset.chbmit.edf import leer_edf
from tfm_comun.dataset.chbmit.ficheros import buscar_edf


def ficheros_del_tramo(edfs, paciente, t_ini, t_fin):
    """Ficheros de un paciente que tienen señal entre t_ini y t_fin, con el trozo que aporta cada uno.

    Parámetros:
        edfs: tabla de F01.01.CHB (edfs_chbmit.csv), con patient, file, t_inicio_s, t_fin_s.
        paciente: 'chb01'.
        t_ini, t_fin: tramo pedido (s de la línea de tiempo del paciente).

    Devuelve:
        DataFrame con una fila por fichero: file, t_inicio_s, t_fin_s (del fichero) y desde_s / hasta_s
        (el trozo del tramo que cae dentro del fichero, en la línea de tiempo del paciente).
    """
    f = edfs[(edfs.patient == paciente) & (edfs.t_fin_s > t_ini) & (edfs.t_inicio_s < t_fin)]
    f = f[['file', 't_inicio_s', 't_fin_s']].sort_values('t_inicio_s').reset_index(drop=True)
    f['desde_s'] = f.t_inicio_s.clip(lower=t_ini)
    f['hasta_s'] = f.t_fin_s.clip(upper=t_fin)
    return f


def canales_comunes(raw):
    """Los 16 canales bipolares comunes con 🏥 TUSZ (CANALES_COMUNES_CHBMIT), sacados de un EDF leído.

    Qué hace:
        - Fichero bipolar (lo normal): coge cada canal por su nombre limpio. Si un canal está repetido
          ('T8-P8-0' y 'T8-P8-1'), se queda con el primero (son la misma resta).
        - Fichero referencial (chb12_27-29): cada canal es un electrodo contra la misma referencia, así que
          el bipolar se calcula restando: FP1-F7 = (FP1 - ref) - (F7 - ref).

    Devuelve:
        Matriz (16 x muestras) en VOLTIOS (como MNE), en el orden de CANALES_COMUNES_CHBMIT.
    """
    limpios = {}
    for nombre in raw.ch_names:
        limpios.setdefault(limpiar_nombre_canal(nombre), nombre)   # el primero de los repetidos
    if all(c in limpios for c in CANALES_COMUNES_CHBMIT):
        return raw.get_data(picks=[limpios[c] for c in CANALES_COMUNES_CHBMIT])

    electrodo = {}
    for limpio, original in limpios.items():
        nombre = limpio.rsplit('-', 1)[0] if limpio.endswith(('-CS2', '-REF')) else limpio   # 'FP1-CS2' -> 'FP1'
        nombre = ERRATAS_NOMBRE.get(nombre, nombre)                                          # '01' -> 'O1'
        if tipo_canal(nombre) == 'eeg' and '-' not in nombre:
            electrodo[nombre] = original
    filas = []
    for canal in CANALES_COMUNES_CHBMIT:
        a, b = canal.split('-')
        assert a in electrodo and b in electrodo, f'No se puede formar {canal} con los canales del fichero.'
        filas.append(raw.get_data(picks=electrodo[a])[0] - raw.get_data(picks=electrodo[b])[0])
    return np.array(filas)


def leer_tramo(edfs, paciente, t_ini, t_fin, notch_hz=None, filtro_hz=None):
    """Lee los 16 canales comunes de un paciente entre t_ini y t_fin, juntando los ficheros que hagan falta.

    Qué hace:
        1. Busca qué ficheros tienen señal en el tramo (ficheros_del_tramo).
        2. De cada uno lee solo su trozo y saca los 16 canales comunes (canales_comunes).
        3. Si se pide, filtra cada trozo POR SEPARADO (un filtro no puede atravesar un hueco: mezclaría
           señal de dos ficheros que no son seguidos). Los primeros y últimos segundos de cada trozo pueden
           tener un pequeño efecto de borde del filtro.
        4. Coloca cada trozo en su sitio de una matriz llena de NaN: lo que queda en NaN es hueco sin grabar.

    Parámetros:
        edfs: tabla de F01.01.CHB (edfs_chbmit.csv).
        paciente: 'chb01'.
        t_ini, t_fin: tramo (s de la línea de tiempo del paciente).
        notch_hz: frecuencia de la red eléctrica a quitar (60 en CHB-MIT, que es de EE. UU.); None = no.
        filtro_hz: (desde, hasta) del paso banda en Hz; hasta puede ser None (solo paso alto). None = no.

    Devuelve:
        Diccionario con:
            senal_uv: matriz (16 x muestras) en µV, con NaN en los huecos.
            tiempos: tiempo de cada muestra (s de la línea de tiempo del paciente).
            fs: frecuencia de muestreo (Hz).
            canales: nombres de las 16 filas (CANALES_COMUNES_CHBMIT).
            ficheros: tabla de ficheros_del_tramo (qué fichero aporta cada trozo).
    """
    ficheros = ficheros_del_tramo(edfs, paciente, t_ini, t_fin)
    assert len(ficheros), f'{paciente}: no hay señal grabada entre {t_ini:.0f} y {t_fin:.0f} s.'
    fs = float(edfs.loc[edfs.file.isin(ficheros.file), 'fs'].iloc[0])
    n = int(round((t_fin - t_ini) * fs))
    senal_uv = np.full((len(CANALES_COMUNES_CHBMIT), n), np.nan)

    for f in ficheros.itertuples():
        raw = leer_edf(buscar_edf(f.file), f.desde_s - f.t_inicio_s, f.hasta_s - f.t_inicio_s)
        trozo = canales_comunes(raw) * 1e6
        if notch_hz:
            trozo = mne.filter.notch_filter(trozo, fs, notch_hz, verbose='error')
        if filtro_hz:
            trozo = mne.filter.filter_data(trozo, fs, filtro_hz[0], filtro_hz[1], verbose='error')
        inicio = int(round((f.desde_s - t_ini) * fs))
        cabe = min(trozo.shape[1], n - inicio, int(round((f.hasta_s - f.desde_s) * fs)))
        senal_uv[:, inicio:inicio + cabe] = trozo[:, :cabe]

    return {'senal_uv': senal_uv, 'tiempos': t_ini + np.arange(n) / fs, 'fs': fs,
            'canales': list(CANALES_COMUNES_CHBMIT), 'ficheros': ficheros}
