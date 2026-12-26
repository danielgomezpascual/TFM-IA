"""El contexto de la sesión: lo normal del paciente ANTES de la crisis, como pista para distinguir focal de generalizada (F05.24.TUSZ).

Motivo para cambiar: que cambie qué se mide del EEG de antes de la crisis, cómo se baraja el control o cuándo se acepta.

Por qué: en los 30 pacientes con crisis de los dos tipos, el tipo va mucho por sesiones (F05.21: 300 de 519 crisis están en
sesiones con un solo tipo; al azar serían unas 88). Si el EEG de esa visita (medicación, sueño, cómo está el paciente ese día)
dice algo del tipo, un modelo que lo vea podría acertar más. Es como un médico que, antes de ver la crisis, mira cómo estaba
el paciente esa mañana.

    lo normal       la mediana de los 10 min ANTERIORES a cada clip, de su mismo fichero (F02.05.TUSZ; la misma que F05.15).
                    Si el clip está en el primer minuto del fichero no hay historia: se usa la de un paciente medio, que no
                    dice nada (se cuenta cuántos)
    medidas()       80 números: el nivel de cada una de las 5 bandas en cada uno de los 16 canales, de lo normal
    barajar()       el CONTROL: a cada clip se le da lo normal de un clip de OTRA sesión del mismo paciente. Si así sale igual
                    de bien, lo que ayuda no es la sesión sino saber quién es el paciente
    juzgar()        la regla, fijada el 2026-12-21 ANTES de entrenar

Riesgo, a contar en la memoria: si el tipo va por sesiones porque cada sesión la anotó una persona distinta, el modelo puede
aprender el criterio del anotador y no algo del paciente. Este notebook no puede distinguirlo.
"""

import numpy as np
import pandas as pd

from tfm_comun.clasificacion.juzgar_mejora import diferencia
from tfm_comun.linea_base.medidas_clip import medidas_de_clips

N_MEDIDAS = 80                      # 5 bandas × 16 canales: las primeras 80 de medidas_de_clips (como crisis_debiles.medidas_diferencia)
MEJORA_MINIMA, NIVEL = 0.02, 0.95   # una sola candidata
SEMILLA_BARAJAR = 42
CANDIDATA = 'con el contexto'


def medidas(normal, pasos=12):
    """(n, 80): el nivel de cada banda y canal de lo normal. Se repite lo normal en los 12 segundos de un clip para usar la misma
    cuenta que con los clips (con un valor fijo, el nivel de la banda es el de lo normal)."""
    x = np.repeat(np.asarray(normal, np.float32)[:, None], pasos, axis=1)
    return medidas_de_clips(x, 'ninguna')[:, :N_MEDIDAS].astype(np.float32)


def barajar(clips, x, semilla=SEMILLA_BARAJAR):
    """(x barajada, de qué clip viene cada fila). Cada clip recibe las medidas de un clip de OTRA sesión del mismo paciente, en la
    misma posición (0, 3, 6 o 9 s). Los pacientes con una sola sesión se quedan como estaban (donante = -1): no hay otra sesión."""
    rng = np.random.default_rng(semilla)
    salida, donante = np.array(x, copy=True), np.full(len(clips), -1)
    t = clips.reset_index(drop=True)
    for _, g in t.groupby(['patient', 'posicion_s'], sort=True):
        if g.session.nunique() < 2:
            continue
        for i, sesion in zip(g.index, g.session):
            donante[i] = rng.choice(g.index[(g.session != sesion).to_numpy()])
            salida[i] = x[donante[i]]
    return salida, donante


def _texto(d):
    return '{:+.3f} [{:+.3f}, {:+.3f}]'.format(*d).replace(',', ';').replace('.', ',').replace(';', ',')


def juzgar(nueva, antes, gemela, barajada):
    """(tabla de condiciones, se acepta). nueva y antes: {'inicio', 'desplazados': notas}; gemela y barajada: notas del inicio.
    Se acepta si cumple las cinco: a) la media de la F1 de focales y generalizadas sube al menos MEJORA_MINIMA con el clip del
    inicio; b) el intervalo (NIVEL) queda por encima de 0; c) con los desplazados no empeora con claridad; d) gana a su gemela,
    el mismo modelo sin el contexto; e) gana al control barajado: si no, lo que ayuda no es la sesión."""
    d, p = (diferencia(nueva[e], antes[e], NIVEL) for e in ('inicio', 'desplazados'))
    g, b = diferencia(nueva['inicio'], gemela, NIVEL), diferencia(nueva['inicio'], barajada, NIVEL)
    filas = [(f'a) sube al menos {MEJORA_MINIMA:+.2f}'.replace('.', ','), _texto(d), d[0] >= MEJORA_MINIMA),
             ('b) intervalo por encima de 0', _texto(d), d[1] > 0),
             ('c) con desplazados no empeora con claridad', _texto(p), p[2] >= 0),
             ('d) gana a su gemela (sin contexto)', _texto(g), g[0] > 0),
             ('e) gana al control barajado', _texto(b), b[0] > 0)]
    tabla = pd.DataFrame(filas, columns=['condición', 'diferencia [intervalo]', 'cumple']).set_index('condición')
    tabla['cumple'] = tabla.cumple.astype(bool)
    return tabla, bool(tabla.cumple.all())
