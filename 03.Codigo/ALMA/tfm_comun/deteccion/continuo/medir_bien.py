"""
Medir bien las alarmas: por EPISODIO, con AVISO PROPIO, por paciente y con control de AZAR (F04.15.TUSZ, 2026-12-17).

Motivo para cambiar: que cambie qué se cuenta como "crisis avisada".

Por qué: en 🏥 TUSZ hay ficheros llenos de crisis. Contando como siempre ("una alarma la toca"), una alarma larga que
empezó con la crisis anterior "avisa" también de las siguientes sin haber hecho nada. Es como un timbre atascado: cada
visita que llega lo oye sonar, pero nadie ha llamado.

    Episodio      crisis seguidas separadas menos de 60 s (la misma fusión que la alarma) cuentan como UNA.
    Aviso propio  la alarma empieza con ese episodio (como pronto, 10 s antes), no venía sonando de antes.
    Azar          las mismas alarmas, movidas a otro momento del mismo fichero: cuánto acertarían sin mirar el EEG.
"""

import numpy as np
import pandas as pd

from tfm_comun.deteccion.continuo.marcas_parametros import MARGEN_AVISO_S, SEPARACION_EPISODIO_S
from tfm_comun.deteccion.continuo.parametros import GRUPOS_EQUILIBRIO


def episodios(crisis, separacion_s=SEPARACION_EPISODIO_S):
    """Una fila por episodio: file, patient, inicio_s, fin_s, n (crisis que junta), grupo (el más repetido) y crisis_id
    (un número propio del episodio, para usar las mismas funciones que con las crisis)."""
    c = crisis.sort_values(['file', 'inicio_s']).reset_index(drop=True)
    fin_antes = c.groupby('file').fin_s.cummax().groupby(c.file).shift()
    empieza = ~(c.inicio_s - fin_antes < separacion_s)
    e = c.assign(episodio=empieza.cumsum()).groupby('episodio').agg(
        file=('file', 'first'), patient=('patient', 'first'), inicio_s=('inicio_s', 'min'), fin_s=('fin_s', 'max'),
        n=('crisis_id', 'size'), grupo=('grupo', lambda g: g.mode()[0])).reset_index(drop=True)
    return e.assign(crisis_id=np.arange(len(e)))


def aviso_propio(al, eventos, margen_s=MARGEN_AVISO_S):
    """Para cada evento (episodio o crisis), si alguna alarma lo toca Y empezó con él (aviso >= inicio - margen_s)."""
    m = eventos[['file', 'crisis_id', 'inicio_s', 'fin_s']].merge(al[['file', 'inicio_s', 'fin_s', 'aviso_s']], on='file',
                                                                  suffixes=('', '_al'))
    m = m[(m.inicio_s_al < m.fin_s) & (m.fin_s_al > m.inicio_s) & (m.aviso_s >= m.inicio_s - margen_s)]
    return eventos.crisis_id.isin(m.crisis_id).to_numpy()


def azar(al, eventos, limites, veces=20, semilla=0):
    """La parte de eventos con aviso propio si cada alarma sonara en otro momento de su fichero (media de varias veces).
    limites: DataFrame por fichero con 'desde' y 'hasta'. Todas las alarmas de un fichero se mueven lo mismo, en círculo."""
    rng = np.random.default_rng(semilla)
    desde, largo = al.file.map(limites.desde).to_numpy(float), al.file.map(limites.hasta - limites.desde).to_numpy(float)
    resultado = []
    for _ in range(veces):
        giro = al.file.map(pd.Series(rng.random(len(limites)), index=limites.index)).to_numpy(float) * largo
        mueve = (al.inicio_s.to_numpy() - desde + giro) % np.maximum(largo, 1e-9) + desde - al.inicio_s.to_numpy()
        movidas = al.assign(inicio_s=al.inicio_s + mueve, fin_s=al.fin_s + mueve, aviso_s=al.aviso_s + mueve)
        resultado.append(aviso_propio(movidas, eventos).mean())
    return float(np.mean(resultado))


def por_paciente(avisado, eventos):
    """(media por paciente, pacientes con algún aviso, pacientes): cada paciente pesa lo mismo, tenga 1 crisis o 100."""
    t = pd.Series(np.asarray(avisado, float)).groupby(eventos.patient.to_numpy()).mean()
    return float(t.mean()), int((t > 0).sum()), len(t)


def equilibrada(avisado, eventos):
    """{grupo: parte avisada} y su media (focales, generalizadas y ausencias pesan lo mismo)."""
    partes = {g: float(np.asarray(avisado)[(eventos.grupo == g).to_numpy()].mean()) for g in GRUPOS_EQUILIBRIO}
    return partes, float(np.mean(list(partes.values())))


def diferencia_pacientes(a, b, eventos, veces=2000, semilla=0):
    """Cuánto cambia la media POR PACIENTE de a a b, con su intervalo del 95 % (se sortean pacientes)."""
    p = eventos.patient.to_numpy()
    d = (pd.Series(np.asarray(b, float)).groupby(p).mean() - pd.Series(np.asarray(a, float)).groupby(p).mean()).to_numpy()
    rng = np.random.default_rng(semilla)
    m = d[rng.integers(0, len(d), (veces, len(d)))].mean(axis=1)
    return {'diferencia': float(d.mean()), 'desde': float(np.quantile(m, .025)), 'hasta': float(np.quantile(m, .975)),
            'mejoran': int((d > 1e-9).sum()), 'empeoran': int((d < -1e-9).sum())}
