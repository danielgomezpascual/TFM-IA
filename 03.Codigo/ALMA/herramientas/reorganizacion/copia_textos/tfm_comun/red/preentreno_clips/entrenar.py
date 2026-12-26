"""
El bucle del preentreno sin etiquetas (F03.06): el codificador DCRNN aprende a adivinar el segundo siguiente.

Motivo para cambiar: que cambie cómo se preentrena (optimizador, cuándo se para).

Como en las otras redes: épocas, lotes barajados, AdamW. Al acabar cada época se mide el error en los pacientes de
validación; se guarda el codificador de la mejor época y se para si en `paciencia` épocas no mejora
(red/entreno/parada_temprana.py, con la nota = −error, porque ahí "más es mejor").
"""

import time

import numpy as np
import pandas as pd
import torch

from tfm_comun.red.entreno.parada_temprana import ParadaTemprana
from tfm_comun.red.preentreno_clips.parametros import ENTRENO_PREENTRENO
from tfm_comun.red.preentreno_clips.perdida import perdida_copiar, perdida_siguiente


class Preentreno(torch.nn.Module):
    """El codificador y la cabeza del segundo siguiente juntos (así se guardan y se optimizan a la vez).

    La cabeza adivina CUÁNTO CAMBIA cada frecuencia del segundo t al t + 1, y se le suma el segundo t:
        adivinado(t + 1) = real(t) + cambio adivinado
    Empieza con la cabeza a cero, o sea, empieza "copiando". Así la red parte de la referencia y solo tiene que
    aprender lo que copiar no ve (lo que sube o baja de forma previsible), en vez de aprender desde nada que el EEG
    se parece de un segundo al siguiente.
    """

    def __init__(self, codificador, cabeza):
        super().__init__()
        self.codificador, self.cabeza = codificador, cabeza
        torch.nn.init.zeros_(self.cabeza.lineal.weight)
        torch.nn.init.zeros_(self.cabeza.lineal.bias)

    def forward(self, x):
        return x + self.cabeza(self.codificador(x))


@torch.no_grad()
def error_medio(modelo, datos, posiciones, lote=256):
    """(error de la red, error de copiar) medios en unos clips."""
    modelo.eval()
    suma_red = suma_copiar = n = 0.0
    for i in range(0, len(posiciones), lote):
        x, mascara, _, _ = datos.lote(posiciones[i:i + lote])
        k = len(x)
        suma_red += perdida_siguiente(modelo(x), x, mascara).item() * k
        suma_copiar += perdida_copiar(x, mascara).item() * k
        n += k
    return suma_red / max(n, 1), suma_copiar / max(n, 1)


def preentrenar(modelo, datos, aprende, valida, ajustes=None, semilla=0, progreso=None):
    """Entrena el Preentreno con parada temprana sobre el error de validación. Devuelve (modelo, historial)."""
    a = {**ENTRENO_PREENTRENO, **(ajustes or {})}
    generador = torch.Generator().manual_seed(int(semilla))
    optimizador = torch.optim.AdamW(modelo.parameters(), lr=a['lr'], weight_decay=a['weight_decay'])
    parada = ParadaTemprana(a['paciencia'])
    aprende, valida = np.asarray(aprende), np.asarray(valida)
    historial = []
    epocas = range(1, a['epocas_max'] + 1)
    for epoca in (epocas if progreso is None else progreso(epocas)):
        inicio = time.perf_counter()
        modelo.train()
        orden = aprende[torch.randperm(len(aprende), generator=generador).numpy()]
        suma = n = 0.0
        for i in range(0, len(orden), a['tamano_lote']):
            x, mascara, _, _ = datos.lote(orden[i:i + a['tamano_lote']], reflejo=a['reflejo'], generador=generador)
            perdida = perdida_siguiente(modelo(x), x, mascara)
            optimizador.zero_grad()
            perdida.backward()
            torch.nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
            optimizador.step()
            suma += perdida.item() * len(x); n += len(x)
        error_valida, error_copiar = error_medio(modelo, datos, valida)
        mejora = parada.actualizar(-error_valida, modelo, epoca)
        historial.append({'epoca': epoca, 'error_aprende': suma / max(n, 1), 'error_valida': error_valida,
                          'error_copiar_valida': error_copiar, 'mejor': mejora, 'segundos': time.perf_counter() - inicio})
        if parada.parar:
            break
    if parada.mejor_estado is not None:
        modelo.load_state_dict(parada.mejor_estado)
    modelo.eval()
    return modelo, pd.DataFrame(historial)
