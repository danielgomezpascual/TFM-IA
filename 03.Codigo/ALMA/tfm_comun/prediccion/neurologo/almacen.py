"""
Contar las puntas de todos los EDF y guardarlas, un .npz por fichero. Si se corta, sigue por donde iba.

Motivo para cambiar: que cambie dónde o cómo se guardan las puntas.
"""

import json

import numpy as np
import pandas as pd

from tfm_comun.prediccion.neurologo import parametros as P
from tfm_comun.prediccion.neurologo.puntas import CANALES, buscar_puntas, puntas_por_minuto
from tfm_comun.pruebas_entrada.filtros import filtrar_banda
from tfm_comun.pruebas_entrada.lectura import FS, leer_trozo

TROZO_S = 3600


def contar_edf(ruta_edf, duracion_s, agujas_hz=()):
    """int16 (minutos completos del EDF, 17): puntas de cada canal y total."""
    partes, n_minutos = [], int(duracion_s // 60)
    for primero in range(0, n_minutos, TROZO_S // 60):
        n, desde = min(TROZO_S // 60, n_minutos - primero), 60 * primero
        senal, validos, leido = leer_trozo('chbmit', ruta_edf, desde, desde + 60 * n)
        limpia = filtrar_banda(senal, FS, 'estrecha', validos, agujas_hz)[:len(CANALES)]
        a = int(round((desde - leido) * FS))
        trozo = limpia[:, a:a + int(60 * n * FS)]
        partes.append(puntas_por_minuto(buscar_puntas(trozo, FS), n, FS))
    return np.concatenate(partes) if partes else np.empty((0, len(CANALES) + 1), np.int16)


def contar_todos(edfs, ruta_edf_de, carpeta, agujas_por_nino, progreso=None):
    """Cuenta los EDF que falten. Devuelve (errores, info), como contexto_largo/almacen.medir_todos()."""
    carpeta.mkdir(parents=True, exist_ok=True)
    reglas = {k: v for k, v in vars(P).items() if k in ('FORMATO', 'BANDA_HZ', 'VECES', 'MIN_UV_RAPIDA', 'MIN_UV', 'MAX_ANCHO_S', 'SUELTA_S',
              'MISMA_PUNTA_S', 'PARECIDA', 'MAX_PARECIDAS', 'A_LA_VEZ_S', 'MAX_CANALES', 'SALTO_UV', 'MUSCULO_HZ', 'MUSCULO_VECES')}
    receta = json.loads(json.dumps({**reglas, 'agujas': agujas_por_nino}))
    origen = carpeta / 'receta.json'
    if origen.exists() and json.loads(origen.read_text(encoding='utf-8')) != receta:
        for viejo in carpeta.glob('*.npz'):
            viejo.unlink()                                             # se contaba de otra forma: de cero
    origen.write_text(json.dumps(receta, indent=4, ensure_ascii=False), encoding='utf-8')
    errores, ahora, ya = [], 0, 0
    filas = list(edfs[['patient', 'file', 'duracion_s']].itertuples(index=False))
    for f in (filas if progreso is None else progreso(filas, desc='EDF', unit='EDF')):
        ruta = carpeta / f'{f.file}.npz'
        if ruta.exists():
            ya += 1
            continue
        try:
            puntas = contar_edf(ruta_edf_de[f.file], f.duracion_s, agujas_por_nino.get(f.patient, ()))
        except Exception as error:
            errores.append((f.file, f'{type(error).__name__}: {error}'[:300]))
            continue
        temporal = carpeta / f'{f.file}.tmp'
        with open(temporal, 'wb') as salida:
            np.savez(salida, puntas=puntas)
        temporal.replace(ruta)
        ahora += 1
    return pd.DataFrame(errores, columns=['file', 'error']), {'medidos ahora': ahora, 'ya estaban': ya}


def leer_nino(edfs_nino, carpeta_puntas, carpeta_minutos):
    """Los minutos de un niño en su línea de tiempo: 't_s', 'puntas' (n, 17) y 'nivel' (n, 80), este de F03.13.CHB."""
    t, puntas, nivel = [], [], []
    for f in edfs_nino.sort_values('t_inicio_s').itertuples():
        with np.load(carpeta_puntas / f'{f.file}.npz') as p, np.load(carpeta_minutos / f'{f.file}.npz') as m:
            n = min(len(p['puntas']), len(m['inicio_s']))
            t.append(f.t_inicio_s + m['inicio_s'][:n]), puntas.append(p['puntas'][:n]), nivel.append(m['nivel'][:n])
    return {'t_s': np.concatenate(t), 'puntas': np.concatenate(puntas), 'nivel': np.concatenate(nivel)}
