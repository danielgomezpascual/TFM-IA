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

Dos opciones nuevas (2026-12-11, solo 🏥 TUSZ, plan "crisis débiles y cortas"); sin ellas, todo queda como antes:
    - fondo (F02.05.TUSZ): lo normal del paciente justo antes de cada clip. Con entrada='eeg_y_fondo', la red recibe
      dos entradas pegadas en el último eje: el EEG normalizado (40) y su diferencia con lo normal (40) -> 80.
    - copias debilitadas (fondo_paciente/debiles.py): filas con 'origen' y 'factor_debil'. Antes del paso 2, el clip
      se debilita: fondo + factor × (clip − fondo). La copia no ocupa memoria: usa el clip original.

Por qué en memoria y no leyendo de disco en cada lote: un conjunto de entrenamiento cabe de sobra (unos cientos de
MB en float16) y así cada época tarda segundos, no minutos.
"""

import numpy as np
import torch

from tfm_comun.adaptador.log_fft import pasos_reales
from tfm_comun.red.clips.espejo import ORIGEN_ESPEJO_COMUN
from tfm_comun.red.clips.normalizar import normalizar_lote, medias_por_paciente, estadisticos_globales

ENTRADAS = ('eeg', 'eeg_y_fondo')       # 'eeg': (…, 40) como siempre · 'eeg_y_fondo': (…, 80) = EEG + EEG − lo normal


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
        fondo: (clips de lfft, 16, 40) de fondo_paciente/clips.cargar_fondo(), en el orden de lfft. Hace falta para
            entrada='eeg_y_fondo' y para las copias debilitadas.
        entrada: una de ENTRADAS.
        Si filas trae 'origen' (copias debilitadas), cada fila usa el clip lfft[origen] y su 'factor_debil'.
    """

    def __init__(self, lfft, filas, clase_positiva, normalizacion, dispositivo, medias=None, en_dispositivo='auto',
                 globales=None, fondo=None, entrada='eeg'):
        assert entrada in ENTRADAS, f'entrada {entrada!r} desconocida: usa una de {ENTRADAS}'
        origen = np.array(filas['origen'], dtype=np.int64) if 'origen' in filas else np.arange(len(filas))     # copia escribible
        factor = np.array(filas['factor_debil'], dtype=np.float32) if 'factor_debil' in filas else np.ones(len(filas), np.float32)
        assert len(filas) == len(lfft) or 'origen' in filas, 'filas y lfft no tienen el mismo número de clips.'
        assert fondo is not None or (entrada == 'eeg' and (factor == 1).all()), \
            'Para la segunda entrada o las copias debilitadas hace falta el fondo de cada clip (F02.05.TUSZ).'
        self.entrada = entrada
        self.dispositivo = torch.device(dispositivo)
        self.normalizacion = normalizacion
        self.pasos = lfft.shape[1]
        if en_dispositivo == 'auto':
            en_dispositivo = self._cabe(lfft)
        lugar = self.dispositivo if en_dispositivo else torch.device('cpu')
        self.en_dispositivo = bool(en_dispositivo)
        self.x = torch.as_tensor(np.asarray(lfft, dtype=np.float16)).to(lugar)
        self.fondo = None if fondo is None else torch.as_tensor(np.asarray(fondo, dtype=np.float16)).to(lugar)
        self.origen = torch.as_tensor(origen, dtype=torch.int64).to(self.dispositivo)
        self.factor = torch.as_tensor(factor).to(self.dispositivo)
        self.y = torch.as_tensor((filas['clase'] == clase_positiva).to_numpy(np.float32)).to(self.dispositivo)
        self.w = torch.as_tensor(filas['peso'].to_numpy(np.float32)).to(self.dispositivo)
        self.reales = torch.as_tensor(pasos_reales(filas['segundos'].to_numpy())).to(self.dispositivo)
        pacientes = filas['patient'].to_numpy()
        pacientes_lfft = np.empty(len(lfft), dtype=object)
        pacientes_lfft[origen] = pacientes                    # el paciente de cada clip de lfft (sin las copias)
        self.medias = None
        if normalizacion == 'paciente':
            nombres, medias = medias if medias is not None else medias_por_paciente(lfft, pacientes_lfft)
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
        """Memoria que ocupan los clips y su fondo (GB)."""
        return (self.x.numel() + (0 if self.fondo is None else self.fondo.numel())) * 2 / 1e9

    @property
    def frecuencias_entrada(self):
        """Lo que mide el último eje de x: 40 con 'eeg' y 80 con 'eeg_y_fondo' (lo que hay que darle a la red)."""
        return self.x.shape[-1] * (1 if self.entrada == 'eeg' else 2)

    def __len__(self):
        return len(self.y)

    def lote(self, posiciones, reflejo=0.0, generador=None):
        """(x, mascara, y, w) de unas filas. reflejo: fracción de clips que se reflejan (solo al entrenar)."""
        pos = torch.as_tensor(np.asarray(posiciones), dtype=torch.int64).to(self.dispositivo)
        origen = self.origen[pos]
        x = self.x[origen.to(self.x.device)].to(self.dispositivo, non_blocking=True).float()
        fondo = None
        if self.fondo is not None:
            fondo = self.fondo[origen.to(self.fondo.device)].to(self.dispositivo, non_blocking=True).float()
            factor = self.factor[pos]
            debiles = factor < 1
            if debiles.any():                                  # copias debilitadas: fondo + factor × (x − fondo)
                f = fondo[debiles][:, None]
                x[debiles] = f + factor[debiles][:, None, None, None] * (x[debiles] - f)
        mascara = torch.arange(self.pasos, device=self.dispositivo)[None, :] < self.reales[pos][:, None]
        x = x.masked_fill(~mascara[:, :, None, None], float('nan'))
        diferencia = None if self.entrada == 'eeg' else torch.nan_to_num(x - fondo[:, None], nan=0.0)
        medias = self.medias[self.grupo[pos]] if self.medias is not None else None
        x = normalizar_lote(x, self.normalizacion, medias, self.globales)
        if diferencia is not None:
            x = torch.cat([x, diferencia], dim=-1)            # (lote, pasos, 16, 80): EEG y EEG − lo normal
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
