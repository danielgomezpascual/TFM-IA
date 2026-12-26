"""El "apellido" de cada falsa alarma: qué había en el EEG cuando sonó.

Motivo para cambiar: que cambie con qué reglas se le pone apellido a una falsa alarma.

Son reglas a la vista, no un modelo ni un diagnóstico: dicen a qué SE PARECE. Para saber si un rasgo importa se compara
con dos cosas: las alarmas buenas y ratos de calma al azar de los MISMOS pacientes. Si el músculo sale igual en la
calma que en las falsas, el músculo no es la causa.
"""

import numpy as np
import pandas as pd

from tfm_comun.deteccion.continuo.parametros import CLIP_S
from tfm_comun.deteccion.falsas import parametros as P

# En orden: cada falsa se queda con el PRIMERO que cumple
RASGOS = ['pegada a una crisis', 'arranque del fichero', 'posible descarga sin anotar', 'artefacto muy grande', 'músculo',
          'ritmo organizado', 'ondas lentas', 'sube todo a la vez']
SIN_RASGO = 'sin rasgo claro'


def con_ventana(avisos, clips, nota):
    """Añade a cada aviso patient, desde_s y hasta_s (su primer y su último clip) y nota_max (la más alta entre ellos).

    Los del vigilante B duran pocos segundos y no van de 2 en 2: se coge el clip que empieza justo antes.
    """
    fichero, desde, nota = clips.file.to_numpy(str), clips.clip_desde_s.to_numpy(float), np.asarray(nota, float)
    cortes = np.r_[0, np.flatnonzero(fichero[1:] != fichero[:-1]) + 1, len(fichero)]
    donde = {fichero[a]: (a, b) for a, b in zip(cortes[:-1], cortes[1:])}
    paciente, filas = clips.patient.to_numpy(str), []
    for f, ini, fin in zip(avisos.file, avisos.inicio_s, avisos.fin_s):
        i, j = donde[f]
        a = i + max(np.searchsorted(desde[i:j], ini + 1e-6) - 1, 0)
        b = max(i + np.searchsorted(desde[i:j], fin - CLIP_S + 1e-6) - 1, a)
        filas.append((paciente[a], desde[a], desde[b], nota[a:b + 1].max()))
    return avisos.reset_index(drop=True).join(pd.DataFrame(filas, columns=['patient', 'desde_s', 'hasta_s', 'nota_max']))


def hueco_a_crisis(avisos, crisis):
    """Segundos entre cada aviso y la crisis más cercana de su fichero (0 = la toca; infinito = no hay ninguna)."""
    a = avisos[['file', 'inicio_s', 'fin_s']].reset_index(drop=True).reset_index()
    c = a.merge(crisis[['file', 'inicio_s', 'fin_s']], on='file', suffixes=('', '_c'))
    hueco = np.maximum(np.maximum(c.inicio_s_c - c.fin_s, c.inicio_s - c.fin_s_c), 0)
    return hueco.groupby(c['index']).min().reindex(range(len(a))).fillna(np.inf).to_numpy()


def ratos_de_calma(clips, avisos, crisis, semilla=P.SEMILLA):
    """Por cada aviso, un rato al azar del MISMO paciente y la misma duración, lejos de alarmas y de crisis."""
    rng = np.random.default_rng(semilla)
    fichero, desde = clips.file.to_numpy(str), clips.clip_desde_s.to_numpy(float)
    cortes = np.r_[0, np.flatnonzero(fichero[1:] != fichero[:-1]) + 1, len(fichero)]
    donde = {fichero[a]: (a, b) for a, b in zip(cortes[:-1], cortes[1:])}
    libre = np.ones(len(clips), bool)
    for t in (avisos, crisis):
        for f, a, b in zip(t.file, t.inicio_s, t.fin_s):
            if f in donde:
                i, j = donde[f]
                d = desde[i:j]
                libre[i:j] &= ~((d < b + P.CERCA_CRISIS_S) & (d + CLIP_S > a - P.CERCA_CRISIS_S))
    paciente, filas = clips.patient.to_numpy(str), []
    for p, g in avisos[avisos.falsa].groupby('patient', sort=True):
        opciones = np.flatnonzero((paciente == p) & libre)
        if len(opciones) == 0:
            continue
        for i, largo in zip(rng.choice(opciones, len(g)), (g.hasta_s - g.desde_s).to_numpy()):
            j = i
            while j + 1 < len(clips) and fichero[j + 1] == fichero[i] and libre[j + 1] and desde[j + 1] <= desde[i] + largo + 1e-6:
                j += 1
            filas.append({'patient': p, 'file': fichero[i], 'desde_s': desde[i], 'hasta_s': desde[j], 'inicio_s': desde[i], 'fin_s': desde[j] + CLIP_S})
    return pd.DataFrame(filas)


def poner_rasgos(avisos, medidas, crisis):
    """Una columna (sí / no) por rasgo, en el orden de RASGOS. avisos: file, inicio_s, fin_s y, si la hay, de_b."""
    hueco = hueco_a_crisis(avisos, crisis)
    de_b = avisos.de_b.to_numpy(bool) if 'de_b' in avisos else np.zeros(len(avisos), bool)
    m = {c: medidas[c].to_numpy(float) for c in ['dudoso', 'pico_uv', 'canales_musculo', 'canales_lentas', 'canales_todo', 'canales_ritmicos']}
    muchos = lambda c: m[c] >= P.CANALES_MINIMOS
    return pd.DataFrame(dict(zip(RASGOS, [
        (hueco > 0) & (hueco < P.CERCA_CRISIS_S), avisos.inicio_s.to_numpy(float) < P.MINUTO_INICIAL_S, (m['dudoso'] > 0) | de_b,
        m['pico_uv'] > P.PICO_ARTEFACTO_UV, muchos('canales_musculo'), muchos('canales_ritmicos'), muchos('canales_lentas'), muchos('canales_todo')])), index=avisos.index)


def apellido(rasgos):
    """El primer rasgo que cumple cada aviso, o SIN_RASGO."""
    r = rasgos[RASGOS].to_numpy(bool)
    return pd.Series(np.where(r.any(1), np.array(RASGOS, dtype=object)[r.argmax(1)], SIN_RASGO), index=rasgos.index)


def por_mirar(falsas, peores, cuantas=P.POR_MIRAR):
    """Las falsas más seguras (nota más alta) de cada uno de los peores, para verlas en la señal."""
    t = falsas[falsas.patient.isin(peores)].sort_values(['patient', 'nota_max'], ascending=[True, False])
    return t.groupby('patient').head(cuantas)[['patient', 'file', 'inicio_s', 'fin_s', 'nota_max', 'apellido']].reset_index(drop=True)
