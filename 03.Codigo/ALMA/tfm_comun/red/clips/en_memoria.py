"""ClipsEnMemoria: guarda los clips de un conjunto (entrenar o examinar) y sirve sus lotes a la red.

Motivo para cambiar: que cambie cómo se monta un lote (orden de los pasos) o cómo se reparten las épocas.

Imagen: fase_03/img/del_reparto_al_lote.png

Qué se hace con cada lote, en orden:
    1. Coger los clips de las filas del lote (float16 en memoria; en la GPU si caben).
    2. RECORTAR: los pasos que pasan de 'segundos' de cada fila pasan a relleno (NaN). Al entrenar, el 💤 con la duración
       de un ⚡ de su paciente (F02.06); al examinar, los segundos reales (no se recorta nada).
    3. MÁSCARA: True en los pasos con señal real. Se la da a la red para que ignore el relleno.
    4. NORMALIZAR con la forma elegida (normalizar.py). Los huecos pasan a 0.
    5. Solo al entrenar: REFLEJO izquierda <-> derecha en una parte de los clips (espejo.py).
Devuelve x (lote, pasos, 16, 40), máscara (lote, pasos), etiqueta (lote,) y peso (lote,).

Por qué en memoria y no leyendo de disco en cada lote: un conjunto de entrenamiento cabe de sobra (unos cientos de
MB en float16) y así cada época tarda segundos, no minutos.
"""

import numpy as np
import torch

from tfm_comun.adaptador.log_fft import pasos_reales
from tfm_comun.red.clips.espejo import ORIGEN_ESPEJO_COMUN
from tfm_comun.red.clips.normalizar import normalizar_lote, medias_por_paciente, estadisticos_globales


class ClipsEnMemoria:
    """Los clips de un conjunto, listos para servir lotes.

    Parámetros:
        lfft: (filas, pasos, 16, 40) float16 de carga.cargar_lfft().
        filas: DataFrame de reparto_final.filas_entrenar() o filas_examinar() (con 'clase', 'peso', 'segundos', 'patient').
        clase_positiva: 'ictal' o 'preictal'.  normalizacion: una de adaptador/normalizacion.NORMALIZACIONES.
        dispositivo: torch.device.  medias: (nombres, medias) de medias_por_paciente() para 'paciente'; si no se da y
            hace falta, se calculan con estos mismos clips (vale en 🏥 TUSZ; en 🧒 CHB-MIT, pasar las del estudio).
        en_dispositivo: True = los clips se copian a la GPU; 'auto' = si caben con holgura.
        globales: (media, desviacion) de estadisticos_globales() para 'global'; si no se da y hace falta, se calculan
            con estos mismos clips (vale para los de ENTRENAMIENTO; al examinar, pasar los del entrenamiento).
    """

    def __init__(self, lfft, filas, clase_positiva, normalizacion, dispositivo, medias=None, en_dispositivo='auto',
                 globales=None):
        self.dispositivo = torch.device(dispositivo)
        self.normalizacion = normalizacion
        self.pasos = lfft.shape[1]
        if en_dispositivo == 'auto':
            en_dispositivo = self._cabe(lfft)
        lugar = self.dispositivo if en_dispositivo else torch.device('cpu')
        self.en_dispositivo = bool(en_dispositivo)
        self.x = torch.as_tensor(np.asarray(lfft, dtype=np.float16)).to(lugar)
        self.y = torch.as_tensor((filas['clase'] == clase_positiva).to_numpy(np.float32)).to(self.dispositivo)
        self.w = torch.as_tensor(filas['peso'].to_numpy(np.float32)).to(self.dispositivo)
        self.reales = torch.as_tensor(pasos_reales(filas['segundos'].to_numpy())).to(self.dispositivo)
        pacientes = filas['patient'].to_numpy()
        self.medias = None
        if normalizacion == 'paciente':
            nombres, medias = medias if medias is not None else medias_por_paciente(lfft, pacientes)
            codigo = {p: k for k, p in enumerate(nombres)}
            assert all(p in codigo for p in np.unique(pacientes)), 'Faltan medias de algún paciente.'
            self.medias = torch.as_tensor(medias).to(self.dispositivo)
            self.grupo = torch.as_tensor(np.array([codigo[p] for p in pacientes])).to(self.dispositivo)
        self.globales = None
        if normalizacion == 'global':
            media, desviacion = globales if globales is not None else estadisticos_globales(lfft)
            self.globales = (torch.as_tensor(media).to(self.dispositivo), torch.as_tensor(desviacion).to(self.dispositivo))
        self.origen_espejo = torch.as_tensor(ORIGEN_ESPEJO_COMUN, device=self.dispositivo)

    def _cabe(self, lfft):
        if self.dispositivo.type != 'cuda':
            return self.dispositivo.type == 'mps'
        libre, _ = torch.cuda.mem_get_info(self.dispositivo)
        return libre > 3 * lfft.size * 2

    @property
    def gb(self):
        """Memoria que ocupan los clips (GB)."""
        return self.x.numel() * 2 / 1e9

    def __len__(self):
        return len(self.y)

    def lote(self, posiciones, reflejo=0.0, generador=None):
        """(x, mascara, y, w) de unas filas. reflejo: fracción de clips que se reflejan (solo al entrenar)."""
        pos = torch.as_tensor(np.asarray(posiciones), dtype=torch.int64)
        x = self.x[pos.to(self.x.device)].to(self.dispositivo, non_blocking=True).float()
        pos = pos.to(self.dispositivo)
        mascara = torch.arange(self.pasos, device=self.dispositivo)[None, :] < self.reales[pos][:, None]
        x = x.masked_fill(~mascara[:, :, None, None], float('nan'))
        medias = self.medias[self.grupo[pos]] if self.medias is not None else None
        x = normalizar_lote(x, self.normalizacion, medias, self.globales)
        if reflejo > 0:
            elegidas = (torch.rand(len(x), generator=generador) < reflejo).to(self.dispositivo)
            if elegidas.any():
                x[elegidas] = x[elegidas][:, :, self.origen_espejo]
        return x, mascara, self.y[pos], self.w[pos]

    def epoca(self, tamano, generador=None, barajar=True):
        """Las posiciones de cada lote de una época: todas las filas una vez, barajadas (o en orden, para examinar)."""
        n = len(self)
        orden = torch.randperm(n, generator=generador).numpy() if barajar else np.arange(n)
        return [orden[i:i + tamano] for i in range(0, n, tamano)]
