"""Las 12 medidas pensadas para distinguir focales (CF) de generalizadas (GN) (F05.11.TUSZ).

Motivo para cambiar: que cambie qué se mide de cada clip para separar focal de generalizada.

Lista CERRADA el 2026-12-18, antes de ver ningún resultado. Una focal es como un fuego que empieza en una habitación; una
generalizada, como un apagón en toda la casa a la vez. Cuatro preguntas:
    A. ¿Un lado más que el otro?     1-4   (sin importar cuál: una focal izquierda y una derecha dan lo mismo)
    B. ¿En pocos sitios o en todos?  5-7
    C. ¿Los dos lados van a la vez?  8-10
    D. ¿Cambia durante el clip?      11-12 (primeros 4 s frente a los últimos 4 s)
Salen de los clips ya guardados (12 segundos x 16 canales x 40 frecuencias, en log10): no hace falta leer el EDF. Por eso
"a la vez" quiere decir "en el mismo segundo": las milésimas no se ven.
No usan la duración de la crisis, el número de clips ni el paciente. Un canal sin señal queda fuera; si faltan demasiados,
la medida queda vacía (NaN) y XGBoost sabe trabajar con huecos.
"""

import warnings

import numpy as np

from tfm_comun.adaptador.log_fft import frecuencias
from tfm_comun.dataset.canales import CANALES_BIPOLARES_COMUNES
from tfm_comun.linea_base.medidas_clip import FS_CLIPS
from tfm_comun.red.clips.espejo import ORIGEN_ESPEJO_COMUN

BANDAS_HZ = {'lentas': (1, 8), 'alfa': (8, 13), 'rapidas': (13, 30)}
TOTAL_HZ = (1, 30)
RITMO_HZ = (2, 20)            # dónde se busca el ritmo principal
CERCA_LOG = 0.3               # "cerca del más fuerte": al menos la mitad de su amplitud (log10 de 2 = 0,3)
MISMO_RITMO_HZ = 1            # dos canales llevan el mismo ritmo si difieren como mucho 1 Hz
VENTANA_S = 4                 # primeros y últimos segundos del clip que se comparan en el grupo D

MEDIDAS = {
    'lado_lentas': 'A1. diferencia entre los dos lados, ondas lentas (1-8 Hz)',
    'lado_alfa': 'A2. diferencia entre los dos lados, alfa (8-13 Hz)',
    'lado_rapidas': 'A3. diferencia entre los dos lados, rápidas (13-30 Hz)',
    'mayor_diferencia_espejo': 'A4. mayor diferencia entre un canal y su espejo',
    'canal_que_sobresale': 'B5. canal más fuerte frente al canal típico',
    'canales_cerca_del_fuerte': 'B6. qué parte de los canales está cerca del más fuerte',
    'delante_menos_detras': 'B7. parte de delante menos parte de detrás',
    'lados_acompasados': 'C8. los dos lados suben y bajan juntos, segundo a segundo',
    'lados_misma_mezcla': 'C9. los dos lados tienen la misma mezcla de ritmos',
    'canales_mismo_ritmo': 'C10. qué parte de los canales lleva el mismo ritmo principal',
    'canales_que_se_suman': 'D11. cuántos canales se suman durante el clip',
    'cambio_de_ritmo': 'D12. cuánto cambia el ritmo principal durante el clip (Hz)',
}
NOMBRES = list(MEDIDAS)

DELANTE = {'FP1-F7', 'F7-T3', 'FP2-F8', 'F8-T4', 'FP1-F3', 'F3-C3', 'FP2-F4', 'F4-C4'}


def _izquierda_y_espejo(canales=CANALES_BIPOLARES_COMUNES):
    """Los 8 canales izquierdos y, en el mismo orden, su espejo derecho (FP1-F7 con FP2-F8...)."""
    izquierda = np.array([i for i, c in enumerate(canales) if int(c.split('-')[1][-1]) % 2 == 1])
    return izquierda, ORIGEN_ESPEJO_COMUN[izquierda]


def _columnas(banda):
    f = frecuencias(FS_CLIPS)
    return np.flatnonzero((f >= banda[0] - 1e-9) & (f < banda[1] - 1e-9))


def _fuerza(total):
    """La fuerza de la onda (log10 de su amplitud, 1-30 Hz) en cada segundo y canal. Vacía si no hay señal.

    Se suma la potencia de todas las frecuencias, así que mandan las ondas grandes, como al mirar el trazado. Con la media
    de los logaritmos, una onda lenta enorme casi no se notaría entre 29 frecuencias.
    """
    return 0.5 * np.log10(np.nanmean(10.0 ** (2 * total), axis=-1))


def _correlacion(a, b):
    """Correlación a lo largo del último eje, sin contar los huecos. Vacía si alguna de las dos no cambia."""
    hueco = ~(np.isfinite(a) & np.isfinite(b))
    a, b = np.where(hueco, np.nan, a), np.where(hueco, np.nan, b)
    a, b = a - np.nanmean(a, axis=-1, keepdims=True), b - np.nanmean(b, axis=-1, keepdims=True)
    escala = np.sqrt(np.nansum(a ** 2, axis=-1) * np.nansum(b ** 2, axis=-1))
    return np.where(escala > 1e-6, np.nansum(a * b, axis=-1) / np.where(escala > 1e-6, escala, 1), np.nan)


def _sin_cuesta(espectro, f):
    """Quita la cuesta natural del EEG (las ondas lentas siempre son más grandes): quedan los ritmos que sobresalen."""
    x = np.log10(f) - np.log10(f).mean()
    pendiente = (espectro * x).sum(axis=-1, keepdims=True) / (x ** 2).sum()
    return espectro - espectro.mean(axis=-1, keepdims=True) - pendiente * x


def _ritmo_principal(espectro):
    """Frecuencia (Hz) que más sobresale en cada canal, entre 2 y 20 Hz. Vacía en los canales sin señal."""
    f = frecuencias(FS_CLIPS)[_columnas(TOTAL_HZ)]
    dentro = (f >= RITMO_HZ[0]) & (f <= RITMO_HZ[1])
    limpio = _sin_cuesta(espectro, f)[..., dentro]
    con_senal = np.isfinite(limpio).all(axis=-1)
    return np.where(con_senal, f[dentro][np.where(np.isfinite(limpio), limpio, -np.inf).argmax(axis=-1)], np.nan)


def _parte_cerca(nivel):
    """De los canales con señal, qué parte está cerca del más fuerte (0 a 1)."""
    con_senal = np.isfinite(nivel)
    cerca = con_senal & (np.nan_to_num(nivel, nan=-np.inf) >= np.nanmax(nivel, axis=1, keepdims=True) - CERCA_LOG)
    return np.where(con_senal.any(axis=1), cerca.sum(axis=1) / np.maximum(con_senal.sum(axis=1), 1), np.nan)


def medidas_focal(lfft, tanda=1000):
    """Las 12 medidas de cada clip: array float32 (clips, 12), en el orden de NOMBRES.

    Parámetros:
        lfft: clips (n, 12, 16, 40) en log10, sin normalizar, con NaN en el relleno y en los canales sin señal.
        tanda: cuántos clips se calculan a la vez (para no llenar la memoria).
    """
    partes = [_una_tanda(np.asarray(lfft[i:i + tanda], dtype=np.float64)) for i in range(0, len(lfft), tanda)]
    return np.concatenate(partes) if partes else np.empty((0, len(NOMBRES)), dtype=np.float32)


def _una_tanda(x):
    izq, der = _izquierda_y_espejo()
    delante = np.array([c in DELANTE for c in CANALES_BIPOLARES_COMUNES])
    m = {}
    with np.errstate(all='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore', category=RuntimeWarning)
        total = x[..., _columnas(TOTAL_HZ)]
        por_segundo = _fuerza(total)                               # (clips, segundos, canales)
        nivel = np.nanmean(por_segundo, axis=1)                    # (clips, canales)
        espectro = np.nanmean(total, axis=1)                       # (clips, canales, frecuencias)
        f = frecuencias(FS_CLIPS)[_columnas(TOTAL_HZ)]
        # A. Un lado frente al otro
        diferencias = []
        for banda, hz in BANDAS_HZ.items():
            por_canal = np.nanmean(x[..., _columnas(hz)], axis=(1, 3))
            d = por_canal[:, izq] - por_canal[:, der]
            m[f'lado_{banda}'] = np.abs(np.nanmean(d, axis=1))
            diferencias.append(np.abs(d))
        m['mayor_diferencia_espejo'] = np.nanmax(np.concatenate(diferencias, axis=1), axis=1)
        # B. En pocos sitios o en todos
        m['canal_que_sobresale'] = np.nanmax(nivel, axis=1) - np.nanmedian(nivel, axis=1)
        m['canales_cerca_del_fuerte'] = _parte_cerca(nivel)
        m['delante_menos_detras'] = np.nanmean(nivel[:, delante], axis=1) - np.nanmean(nivel[:, ~delante], axis=1)
        # C. A la vez
        segundos = np.swapaxes(por_segundo, 1, 2)                  # (clips, canales, segundos)
        m['lados_acompasados'] = np.nanmean(_correlacion(segundos[:, izq], segundos[:, der]), axis=1)
        limpio = _sin_cuesta(espectro, f)
        m['lados_misma_mezcla'] = np.nanmean(_correlacion(limpio[:, izq], limpio[:, der]), axis=1)
        ritmo = _ritmo_principal(espectro)
        iguales = (np.abs(ritmo[:, :, None] - ritmo[:, None, :]) <= MISMO_RITMO_HZ).sum(axis=2)     # cuenta el propio canal
        m['canales_mismo_ritmo'] = iguales.max(axis=1) / np.where(np.isfinite(ritmo).any(axis=1), np.isfinite(ritmo).sum(axis=1), np.nan)
        # D. Del principio al final del clip
        m['canales_que_se_suman'] = (_parte_cerca(np.nanmean(por_segundo[:, -VENTANA_S:], axis=1))
                                     - _parte_cerca(np.nanmean(por_segundo[:, :VENTANA_S], axis=1)))
        m['cambio_de_ritmo'] = np.nanmedian(_ritmo_principal(np.nanmean(total[:, -VENTANA_S:], axis=1))
                                            - _ritmo_principal(np.nanmean(total[:, :VENTANA_S], axis=1)), axis=1)
    return np.stack([m[c] for c in NOMBRES], axis=1).astype(np.float32)
