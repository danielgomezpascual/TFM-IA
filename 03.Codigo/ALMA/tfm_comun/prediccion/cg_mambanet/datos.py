"""
De minutos guardados a ventanas de 10 segundos listas para la red.

Motivo para cambiar: que cambie cómo se corta, se normaliza o se sirve una ventana.
"""

import numpy as np
import pandas as pd
import torch

from tfm_comun.prediccion.cg_mambanet import parametros as P

MUESTRAS_VENTANA = P.VENTANA_S * P.FS_HZ


def ventanas(minutos):
    """Una fila por ventana de 10 s con señal completa. minutos: con patient, id_clip, clase, fila (en el .npy de su niño) y segundos_validos.

    Un ⏳ que acaba a mitad de minuto tiene menos ventanas; si no llega ni a una, se queda la primera, con el final a cero.
    """
    m = minutos[['patient', 'id_clip', 'clase', 'fila', 'segundos_validos']].reset_index(drop=True)
    cuantas = np.clip(m.segundos_validos // P.VENTANA_S, 1, P.VENTANAS_POR_MINUTO).astype(int).to_numpy()
    v = m.loc[np.repeat(np.arange(len(m)), cuantas)].reset_index(drop=True)
    return v.assign(trozo=np.concatenate([np.arange(c) for c in cuantas]) if len(m) else [])


def senal_de(v, senales):
    """La señal de unas ventanas: float16 (ventanas, 16, 2000) en µV. senales: {niño: ruta de su .npy}."""
    x = np.empty((len(v), P.CANALES, MUESTRAS_VENTANA), np.float16)
    for nino, filas in v.groupby('patient').indices.items():
        guardada = np.load(senales[nino], mmap_mode='r')
        g = v.iloc[filas]
        for minuto, donde in g.groupby('fila').indices.items():                # cada minuto se lee una vez
            trozos = np.asarray(guardada[minuto]).reshape(P.CANALES, P.VENTANAS_POR_MINUTO, MUESTRAS_VENTANA)
            x[filas[donde]] = trozos[:, g.trozo.to_numpy()[donde]].transpose(1, 0, 2)
    return x


class Ventanas:
    """Las ventanas de un conjunto en memoria (en la tarjeta gráfica si caben), servidas por lotes y normalizadas."""

    def __init__(self, v, senales, dispositivo, media=None, desviacion=None, quitar_picos=False):
        x = senal_de(v, senales)
        if quitar_picos:                                                       # [A] solo al estudiar
            vale = np.abs(x).max(axis=(1, 2)) <= P.TOPE_UV
            x, v = x[vale], v[vale].reset_index(drop=True)
        self.v, self.dispositivo = v, dispositivo
        cabe = dispositivo.type == 'cuda' and torch.cuda.mem_get_info(dispositivo)[0] > 2.5 * x.nbytes
        self.x = torch.from_numpy(x).to(dispositivo if cabe else 'cpu')
        self.y = torch.as_tensor((v.clase == 'preictal').to_numpy(np.float32)).to(dispositivo)
        if media is None:                                                      # la escala sale SOLO del estudio
            suma = suma2 = 0.0
            for i in range(0, len(x), 1000):
                p = np.clip(x[i:i + 1000].astype(np.float64), -P.TOPE_UV, P.TOPE_UV)
                suma, suma2 = suma + p.sum(axis=(0, 2)), suma2 + (p ** 2).sum(axis=(0, 2))
            n = len(x) * MUESTRAS_VENTANA
            media = torch.as_tensor(suma / n, dtype=torch.float32)
            desviacion = torch.as_tensor(np.sqrt(np.maximum(suma2 / n - (suma / n) ** 2, 1e-2)), dtype=torch.float32)
        self.media, self.desviacion = media.to(dispositivo), desviacion.to(dispositivo)

    def __len__(self):
        return len(self.y)

    def lote(self, posiciones):
        p = torch.as_tensor(np.asarray(posiciones), dtype=torch.int64)
        x = self.x[p.to(self.x.device)].to(self.dispositivo, non_blocking=True).float().clamp_(-P.TOPE_UV, P.TOPE_UV)
        return (x - self.media[None, :, None]) / self.desviacion[None, :, None], self.y[p.to(self.dispositivo)]


def igualar(v, azar):
    """Las mismas ventanas de calma que de ⏳ en cada niño, elegidas al azar (como el artículo, pero niño a niño)."""
    partes = []
    for _, g in v.groupby('patient'):
        pre, calma = g.index[g.clase == 'preictal'], g.index[g.clase == 'interictal']
        n = min(len(pre), len(calma))
        partes += [azar.choice(pre, n, replace=False), azar.choice(calma, n, replace=False)]
    return v.loc[np.sort(np.concatenate(partes))].reset_index(drop=True)


def por_minuto(v, notas):
    """La nota de cada minuto: la media de sus ventanas."""
    return pd.DataFrame({'patient': v.patient.to_numpy(), 'id_clip': v.id_clip.to_numpy(), 'nota': notas}).groupby(['patient', 'id_clip'], as_index=False).nota.mean()
