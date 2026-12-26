"""Una crisis de 🧒 CHB-MIT, lista para las mismas figuras que las de TUSZ: cómo se extiende, sus ritmos y el cerebro 3D (F06.03.CHB).

Motivo para cambiar: que cambie cómo se recupera la señal de cada electrodo en CHB-MIT.

El problema: CHB-MIT no guarda electrodos, guarda RESTAS de dos electrodos vecinos (FP1-F7...). El cerebro 3D necesita electrodos.
La solución: con bastantes restas encadenadas se puede deshacer la cuenta. Es como saber "Ana mide 5 cm más que Luis" y "Luis 3 más que
Eva": falta un dato, la altura media, y se pone que sea 0 (referencia promedio, la que pide sLORETA).
Hace falta que las restas unan los dos lados de la cabeza: lo hacen T7-FT9, FT9-FT10 y FT10-T8. Sin ellas, no se puede y se dice.

    leer_crisis(ruta_edf, segundo)   -> CrisisLeida, como en propagacion.py
"""

import mne
import numpy as np

from tfm_comun.dataset.canales import CANALES_BIPOLARES_COMUNES
from tfm_comun.dataset.chbmit.anotaciones import crisis_del_fichero
from tfm_comun.dataset.chbmit.canales import NOMBRE_ANTIGUO, electrodos_canal
from tfm_comun.dataset.chbmit.edf import leer_edf
from tfm_comun.explicabilidad.propagacion import MARGEN_S, CrisisLeida
from tfm_comun.senal.tramos_origen import BASAL_MINIMO_S, recortar_inicio_plano, tramos_origen

NECESARIOS = sorted({e for c in CANALES_BIPOLARES_COMUNES for e in c.split('-')})


def _juntos(pares, desde):
    """Los electrodos a los que se llega desde uno, saltando de resta en resta."""
    dentro, crece = {desde}, True
    while crece:
        nuevos = {e for p in pares if dentro & set(p) for e in p} - dentro
        dentro, crece = dentro | nuevos, bool(nuevos)
    return dentro


def a_electrodos(raw):
    """Raw con un canal por electrodo (nombres antiguos: T3, T4, T5 y T6) y referencia promedio. ValueError si no se puede."""
    restas = {}
    for i, c in enumerate(raw.ch_names):
        par = electrodos_canal(c)
        if par:
            restas.setdefault(tuple(NOMBRE_ANTIGUO.get(e, e) for e in par), i)                 # los repetidos (T8-P8) cuentan una vez
    unidos = _juntos(restas, 'FP1')
    faltan = [e for e in NECESARIOS if e not in unidos]
    if faltan:
        raise ValueError(f'este EDF no tiene restas que unan todos los electrodos (faltan {", ".join(faltan)})')
    usadas, electrodos = {p: i for p, i in restas.items() if set(p) <= unidos}, sorted(unidos)
    cuenta = np.zeros((len(usadas) + 1, len(electrodos)))
    for fila, (a, b) in enumerate(usadas):
        cuenta[fila, electrodos.index(a)], cuenta[fila, electrodos.index(b)] = 1, -1
    cuenta[-1] = 1                                                                              # la media de todos, a 0
    datos = np.vstack([raw.get_data(picks=list(usadas.values())), np.zeros(raw.n_times)])
    deshecha = np.linalg.pinv(cuenta) @ datos
    salida = mne.io.RawArray(deshecha, mne.create_info(electrodos, raw.info['sfreq'], 'eeg'), first_samp=raw.first_samp, verbose='error')
    return salida


def leer_crisis(ruta_edf, segundo):
    """La crisis anotada más cercana a ese segundo del EDF. ValueError si no hay calma con la que compararla o no se pueden sacar los electrodos."""
    todas = crisis_del_fichero(ruta_edf).sort_values('inicio_s').reset_index(drop=True)
    if todas.empty:
        raise ValueError('el EDF no tiene ninguna crisis')
    lejos = np.maximum(todas.inicio_s - segundo, segundo - todas.fin_s).clip(lower=0)
    cual = int(lejos.to_numpy().argmin())
    cabecera = mne.io.read_raw_edf(ruta_edf, preload=False, verbose='error')
    inicio, basal, nota = tramos_origen(todas, cual, cabecera.n_times / cabecera.info['sfreq'])
    if basal is None:
        raise ValueError(nota)
    crisis = todas.iloc[cual].copy()
    crisis['tramo_inicio'] = inicio
    raw = a_electrodos(leer_edf(ruta_edf, min(basal[0], crisis.inicio_s - MARGEN_S), max(basal[1], crisis.fin_s + MARGEN_S)))
    basal = recortar_inicio_plano(raw.get_data() * 1e6, raw.info['sfreq'], basal, raw.first_samp / raw.info['sfreq'])
    if basal[1] - basal[0] < BASAL_MINIMO_S:
        raise ValueError(f'quedan menos de {BASAL_MINIMO_S} s de calma con señal')
    return CrisisLeida(raw, crisis, basal, nota, todas.drop(index=cual))
