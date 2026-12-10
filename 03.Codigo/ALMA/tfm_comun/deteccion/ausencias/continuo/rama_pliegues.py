"""
Los modelos del detector de ausencias por pliegues, exactamente como en F03.15.TUSZ (uno por paciente con ausencias).

Motivo para cambiar: que cambie qué clips aprenden en cada pliegue o cómo se reconstruye el modelo de F03.15.TUSZ.

En sencillo: F03.15.TUSZ no guardó los 12 modelos de los pliegues (solo sus notas). XGBoost con semilla fija sale
siempre igual, así que se vuelven a entrenar IGUAL (mismos clips, mismas medidas, mismos pesos) y se comprueba que dan
las mismas notas que entonces. Cada paciente con ausencias tiene su pliegue: su modelo aprendió con los otros 11.
"""

import numpy as np

from tfm_comun.deteccion.ausencias import parametros as PA
from tfm_comun.deteccion.ausencias.pesos import grupo, pesos
from tfm_comun.deteccion.modelo_general import entrenar


def preparar_clips(clips):
    """Los clips de F03.14.TUSZ con lo que hace falta para aprender: su grupo y si pueden aprender (como F03.15.TUSZ §5).

    Pueden aprender: 🔵 train + 🟡 dev, con grupo (no 🚫 excluido), sin marca de artefacto o plano y sin ser 💤 dudoso.
    """
    c = clips.copy()
    c['grupo_entreno'] = grupo(c)
    estudio = c.split.isin(['train', 'dev']).to_numpy()
    marcado = (c.encima_umbral | c.plano).to_numpy(bool) if PA.QUITAR_MARCADOS_ENTRENO else np.zeros(len(c), bool)
    c['puede_aprender'] = estudio & c.grupo_entreno.notna().to_numpy() & ~marcado & ~c.dudoso.to_numpy(bool)
    c['estudio'] = estudio
    return c


def pliegue_de_paciente(clips):
    """{paciente con ausencias: su pliegue} (solo 🔵 train + 🟡 dev)."""
    aus = clips[clips.estudio & clips.clase.eq('ausencia')]
    return aus.drop_duplicates('patient').set_index('patient').pliegue.astype(int).to_dict()


def modelo_pliegue(clips, medidas, k):
    """El XGBoost del pliegue k: aprende con todo lo que puede aprender salvo el pliegue k (F03.15.TUSZ §6)."""
    entreno = clips.puede_aprender.to_numpy() & clips.pliegue.ne(k).to_numpy()
    filas = clips[entreno]
    return entrenar(medidas[entreno], filas.clase.eq('ausencia').to_numpy(int), pesos(filas, PA.PESO_GRUPOS),
                    PA.AJUSTES_XGBOOST_AUSENCIAS, PA.SEMILLA_AUSENCIAS)


def examen_pliegue(clips, k):
    """Máscara de los clips que examina el pliegue k en F03.15.TUSZ (para comprobar que el modelo es el mismo)."""
    return clips.estudio.to_numpy() & clips.pliegue.eq(k).to_numpy()
