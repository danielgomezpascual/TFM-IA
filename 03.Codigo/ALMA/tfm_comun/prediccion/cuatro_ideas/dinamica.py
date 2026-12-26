"""
Idea 1: ¿el EEG se vuelve "perezoso" antes de una crisis?

Motivo para cambiar: que cambie cómo se mide la dinámica del minuto.

En sencillo: antes de un cambio brusco, muchos sistemas tardan más en volver a su sitio cuando se mueven (como un columpio cansado). En el EEG se
notaría en que un instante se parece más al siguiente (más "memoria") y en que cambia el equilibrio entre ondas lentas y rápidas (la "cuesta").
Maturana et al. 2020 lo vieron en EEG de dentro del cráneo, y en horas o días: aquí, por fuera y minuto a minuto, está sin comprobar.

Todo se mide DENTRO del minuto. No se mira la media hora anterior: a los primeros ⏳ les faltaría historia guardada, y ese hueco ya sería una pista.
"""

import warnings

import numpy as np

from tfm_comun.dataset.canales import CANALES_BIPOLARES_COMUNES
from tfm_comun.prediccion.cuatro_ideas import parametros as P

MEDIDAS = {
    'fuerza': 'cuánta energía tiene la onda',
    'cuesta': 'cuánto caen las ondas rápidas frente a las lentas',
    'memoria_onda': 'cuánto tarda la onda en dejar de parecerse a sí misma (segundos)',
    'memoria_minuto': 'si la energía de un segundo se parece a la del siguiente',
    'vaiven': 'cuánto sube y baja la energía a lo largo del minuto',
}
HZ = np.arange(1, 41)
_RETRASOS = np.arange(0, 0.5, 0.002)
_COSENOS = np.cos(2 * np.pi * _RETRASOS[:, None] * HZ[None])                          # (retrasos, Hz)
_CUESTA = (HZ >= P.PENDIENTE_HZ[0]) & (HZ <= P.PENDIENTE_HZ[1]) & ~((HZ >= P.SIN_HZ[0]) & (HZ < P.SIN_HZ[1]))


def nombres():
    return [f'{m}_{c}' for m in MEDIDAS for c in CANALES_BIPOLARES_COMUNES]


def dinamica(lfft):
    """(minutos, 80) a partir de los ritmos guardados en F03.21.CHB: (minutos, 60 s, 16 canales, 40 Hz), log10 de la amplitud, NaN en el relleno."""
    x = 2 * np.asarray(lfft, np.float32)                                              # log10 de la potencia
    with np.errstate(all='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)                               # canales vacíos: NaN, sin avisar
        potencia = np.nanmean(10 ** x, axis=1)                                        # (minutos, canales, Hz)
        # 1) Fuerza y cuesta del espectro
        fuerza = np.log10(potencia.sum(-1))
        f = np.log10(HZ[_CUESTA]) - np.log10(HZ[_CUESTA]).mean()
        cuesta = -(np.nanmean(x, axis=1)[..., _CUESTA] * f).sum(-1) / (f ** 2).sum()
        # 2) Memoria de la onda: el primer retraso en que la autocorrelación baja de la mitad
        auto = np.einsum('mcf,rf->mcr', potencia, _COSENOS) / potencia.sum(-1)[..., None]
        memoria_onda = np.where(np.isfinite(fuerza), _RETRASOS[np.argmax(auto < 0.5, axis=-1)], np.nan)
        # 3) Segundo a segundo: memoria y vaivén de la energía
        energia = np.log10((10 ** x).sum(-1))                                         # (minutos, segundos, canales)
        vaiven = np.nanstd(energia, axis=1)
        d = energia - np.nanmean(energia, axis=1, keepdims=True)
        memoria_minuto = np.nanmean(d[:, 1:] * d[:, :-1], axis=1) / vaiven ** 2
    salida = np.concatenate([fuerza, cuesta, memoria_onda, memoria_minuto, vaiven], axis=1).astype(np.float32)
    salida[np.isfinite(x[:, :, :, 0]).any(axis=2).sum(axis=1) < P.MIN_SEGUNDOS] = np.nan
    salida[~np.isfinite(salida)] = np.nan
    return salida
