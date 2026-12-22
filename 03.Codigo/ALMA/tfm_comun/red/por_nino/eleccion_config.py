"""
GRU desde cero con el entrenamiento elegido en cada ronda de cada niño, solo con sus minirrondas (F03.08.CHB).

Motivo para cambiar: que cambie cómo se elige el entrenamiento de cada niño.

Imagen: fase_03_prediccion/chbmit/img/elegir_entrenamiento.png

En cada ronda de un niño:
    1. Para cada forma de entrenar (CONFIGS_GRU: épocas × tamaño de la memoria) se hacen las minirrondas: sin cada
       crisis del estudio, se entrena una GRU nueva y se pone nota a esa crisis. Con todas esas notas de prueba se
       mide la AUC de esa forma de entrenar EN EL ESTUDIO.
    2. Se elige la forma con más AUC (si no se puede medir o empatan, la de F03.05.CHB).
    3. Con la forma elegida se entrena con TODO el estudio y se pone nota al examen.
    4. Las notas de prueba de la forma elegida sirven después para elegir la forma de alarmar (como en F03.05.CHB).
El examen no interviene en ninguna elección. Es "validación cruzada anidada": se elige dentro, se mide fuera.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from tfm_comun.linea_base.minirrondas import COLUMNAS_INTERNAS
from tfm_comun.linea_base.por_ronda import COLUMNAS_NOTA, tiempo_clip
from tfm_comun.red.clips.en_memoria import ClipsEnMemoria
from tfm_comun.red.clips.normalizar import medias_por_paciente
from tfm_comun.red.modelo import crear_red
from tfm_comun.red.por_nino.entrenar import entrenar_fijo, puntuar
from tfm_comun.red.por_nino.parametros import (ARQUITECTURA, CONFIG_GRU_POR_DEFECTO, CONFIGS_GRU, DESDE_CERO,
                                               NORMALIZACION_RED)
from tfm_comun.red.reproducibilidad import fijar_semillas


def _entrenar(config, datos, posiciones, semilla, dispositivo):
    """Una GRU nueva con esa forma de entrenar, entrenada con `posiciones`."""
    fijar_semillas(semilla)
    red = crear_red(16, 40, {**ARQUITECTURA, 'memoria_gru': config['memoria_gru']}).to(dispositivo)
    return entrenar_fijo(red, datos, posiciones, {**DESDE_CERO, 'epocas': config['epocas']}, semilla)


def notas_config_nino(lfft, posicion, examen, estudio, esquema, dispositivo, semillas, configs=None,
                      clase_positiva='preictal', normalizacion=NORMALIZACION_RED, progreso=None):
    """Notas del examen (con la forma elegida), notas de prueba de la forma elegida y control de cada ronda.

    Devuelve (notas, internas, control). control: una fila por ronda con la AUC de prueba de cada forma
    ('auc_<forma>'), la elegida y cuántos clips del examen se usaron al entrenar (tiene que ser 0).
    """
    configs = CONFIGS_GRU if configs is None else configs
    notas, internas, control = [], [], []
    grupos = list(examen.groupby('ronda'))
    for ronda, x in (grupos if progreso is None else progreso(grupos, leave=False, desc=f'{examen.patient.iloc[0]} · rondas')):
        e = estudio[estudio.ronda == ronda].reset_index(drop=True)
        if not len(e) or e.clase.nunique() < 2:
            continue
        medias = medias_por_paciente(lfft[posicion.loc[e.id_clip].to_numpy()], e.patient.to_numpy())
        filas = pd.concat([e, x], ignore_index=True)
        datos = ClipsEnMemoria(lfft[posicion.loc[filas.id_clip].to_numpy()], filas, clase_positiva, normalizacion,
                               dispositivo, medias=medias)
        pos_e, pos_x = np.arange(len(e)), np.arange(len(e), len(filas))
        pliegues = sorted(e.loc[e.clase == clase_positiva, 'pliegue'].unique())
        # 1) Minirrondas de cada forma de entrenar
        prueba, auc_forma = {}, {}
        for nombre, config in configs.items():
            partes = []
            for k in pliegues:
                fuera = (e.pliegue == k).to_numpy()
                if e.clase[~fuera].nunique() < 2:
                    continue
                n = np.mean([puntuar(_entrenar(config, datos, pos_e[~fuera], s, dispositivo), datos, pos_e[fuera])
                             for s in semillas], axis=0)
                partes.append(e[fuera].assign(pliegue_interno=int(k), nota=n))
            prueba[nombre] = pd.concat(partes, ignore_index=True) if partes else None
            p = prueba[nombre]
            auc_forma[nombre] = (roc_auc_score(p.clase == clase_positiva, p.nota)
                                 if p is not None and p.clase.nunique() == 2 else np.nan)
        # 2) La forma elegida (solo con el estudio)
        validas = {k: v for k, v in auc_forma.items() if not np.isnan(v)}
        elegida = max(validas, key=validas.get) if validas else CONFIG_GRU_POR_DEFECTO
        if validas and validas[elegida] <= validas.get(CONFIG_GRU_POR_DEFECTO, -1):
            elegida = CONFIG_GRU_POR_DEFECTO
        # 3) Examen con la forma elegida y todo el estudio
        nx = np.mean([puntuar(_entrenar(configs[elegida], datos, pos_e, s, dispositivo), datos, pos_x) for s in semillas], axis=0)
        notas.append(x.assign(esquema=esquema, t_s=tiempo_clip(x), t_fin_tramo_s=x.t_fin_s, nota=nx,
                              config=elegida)[COLUMNAS_NOTA + ['config']])
        # 4) Notas de prueba de la forma elegida, para elegir la alarma
        if prueba[elegida] is not None:
            d = prueba[elegida]
            internas.append(d.assign(esquema=esquema, pieza=d.id_tramo + '_' + d.desde_s.astype(str),
                                     t_s=tiempo_clip(d))[COLUMNAS_INTERNAS])
        control.append({'patient': x.patient.iloc[0], 'ronda': ronda, 'crisis_estudio': len(pliegues),
                        'elegida': elegida, 'examen_al_entrenar': int(e.id_clip.isin(x.id_clip).sum()),
                        **{f'auc_{k}': v for k, v in auc_forma.items()}})
        del datos
    vacia_n, vacia_i = pd.DataFrame(columns=COLUMNAS_NOTA + ['config']), pd.DataFrame(columns=COLUMNAS_INTERNAS)
    return (pd.concat(notas, ignore_index=True) if notas else vacia_n,
            pd.concat(internas, ignore_index=True) if internas else vacia_i, pd.DataFrame(control))
