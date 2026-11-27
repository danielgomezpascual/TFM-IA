"""
Lectura de ficheros EDF de 🧒 CHB-MIT con MNE (misma función que tusz/edf.py).

Motivo para cambiar: que cambie cómo se leen los EDF de CHB-MIT.
Qué es cada canal no se decide aquí, sino en chbmit/canales.py.
"""

import mne

from tfm_comun.dataset.chbmit.canales import tipo_canal


def leer_edf(ruta_edf, inicio_s=None, fin_s=None):
    """Lee un EDF de CHB-MIT (entero o solo un trozo) y lo deja listo para trabajar.

    Qué hace:
        1. Abre el EDF con MNE sin cargar la señal (solo la cabecera).
        2. Si se pide un trozo, lo recorta ANTES de cargar (solo se lee del disco lo necesario).
        3. Carga la señal y pone a cada canal su tipo (eeg, ecg, eog, misc). Los nombres se dejan como
           vienen ('FP1-F7'); los repetidos los deja MNE con '-0', '-1' ('T8-P8-0', 'T8-P8-1').
        No añade anotaciones: eso es cosa de anotaciones.py.

    Parámetros:
        ruta_edf: ruta del .edf.
        inicio_s, fin_s: trozo a leer, en segundos desde el inicio del fichero (None = desde el
            principio / hasta el final). Se ajustan a los límites del fichero.

    Devuelve:
        mne.io.Raw con la señal en voltios (256 Hz en todo CHB-MIT).
    """
    raw = mne.io.read_raw_edf(ruta_edf, preload=False, verbose='error')
    if inicio_s is not None or fin_s is not None:
        inicio = max(0.0, inicio_s or 0.0)
        fin = min(raw.times[-1], fin_s if fin_s is not None else raw.times[-1])
        raw.crop(tmin=inicio, tmax=fin)
    raw.load_data(verbose='error')
    raw.set_channel_types({c: tipo_canal(c) for c in raw.ch_names}, on_unit_change='ignore',
                          verbose='error')
    return raw


def cabecera_edf(ruta_edf):
    """Lo que dice la cabecera de un EDF, sin leer la señal (muy rápido): para el inventario.

    Devuelve un diccionario con:
        inicio: fecha y hora de inicio (datetime). En CHB-MIT las fechas son inventadas (año 2074-2076),
            pero se conserva el tiempo que pasa entre los ficheros de un mismo paciente: sirve para
            ordenarlos y medir los huecos entre ellos (mejor que la hora del resumen, que no tiene día).
        duracion_s, fs (Hz), n_canales y canales (lista con los nombres tal como los deja MNE).
    """
    raw = mne.io.read_raw_edf(ruta_edf, preload=False, verbose='error')
    return {'inicio': raw.info['meas_date'], 'duracion_s': raw.n_times / raw.info['sfreq'],
            'fs': raw.info['sfreq'], 'n_canales': len(raw.ch_names), 'canales': raw.ch_names}
