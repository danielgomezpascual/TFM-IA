"""Parámetros del adaptador (F02.05): cuánto dura un clip en cada corpus y qué se ve de cada segundo.

Motivo para cambiar: que cambie la duración del clip, el paso, las frecuencias o los mínimos.

Imagen: fase_02_preparacion/img/clip_paso_a_paso.png (de un clip a la matriz pasos × canales × frecuencias)

Por qué un clip distinto en cada corpus (como Tang et al., 2022, que prueba 12 y 60 s):
    - 🏥 TUSZ = DETECTAR (¿hay crisis ahora?). Las crisis pueden ser muy cortas (🟩 absz (🔹) dura unos 6 s de
      mediana): con 12 s casi todo el clip es crisis.
    - 🧒 CHB-MIT = PREDECIR (¿viene una crisis?). Los cambios antes de una crisis son lentos: 60 s dan más contexto.
"""

CLIP_S = {'tusz': 12, 'chbmit': 60}   # duración de un clip (s) en cada corpus


PASO_S = 1                            # cada clip se lee segundo a segundo: 12 o 60 pasos (resolución de 1 Hz)


FRECUENCIA_MIN_HZ = 1                 # 0 Hz (el nivel medio) no dice nada del ritmo cerebral


FRECUENCIA_MAX_HZ = 40                # la señal de F02.02 viene filtrada a 0,5-40 Hz


SALTO_CRISIS_S = {'tusz': 2}          # 🏥 TUSZ, tramos ⚡ ictal (con su contexto de F02.01.TUSZ): un clip cada 2 s, con
                                      # solape, para que la crisis caiga en cualquier posición del clip, como en un
                                      # fichero real (plan "crisis débiles y cortas", 2026-12-10). El resto, sin solape


MIN_SEGUNDOS_CRISIS_CLIP = 2          # un clip de un tramo ⚡ cuenta como crisis si lleva al menos 2 s de crisis (o la
                                      # crisis entera, si dura menos); con menos, es casi todo contexto y no se usa


MIN_SEGUNDOS_CLIP = 2                 # un clip corto (final de un tramo, crisis corta) se guarda si tiene al menos 2 s
                                      # de señal; el resto se rellena con ceros (la absz más corta de TUSZ dura 2,4 s)


UMBRAL_PICO_UV = 1_000                # SOLO para marcar: clips con algún valor por encima de 1.000 µV (casi seguro
                                      # artefacto). No se tira nada: se decide en la Fase 3 sin repetir F02.05


UMBRAL_PLANO_UV = 10                  # SOLO para marcar: clips cuyo valor más alto no llega a 10 µV en ningún canal.
                                      # Un EEG real siempre se mueve más: es un equipo desconectado o apagado (señal plana)


FORMATO_CLIPS = 'log10_sin_normalizar_v3'   # qué hay en los .npy de clips/. Si cambia, hay que repetir F02.05 entero
                                             # v3 (2026-12-11): ⚡ de 🏥 TUSZ con contexto y solape (SALTO_CRISIS_S)


AMPLITUD_MINIMA = 1e-6                # suelo antes del logaritmo (log10(0) no existe)


ENERGIA_MINIMA = 1e-12                # por debajo, el canal del clip se considera sin señal (canal a 0)


def clip_s(corpus):
    """Duración del clip (s) de un corpus: clip_s('tusz') -> 12 · clip_s('chbmit') -> 60."""
    assert corpus in CLIP_S, f'Corpus {corpus!r} desconocido. Usa uno de {list(CLIP_S)}.'
    return CLIP_S[corpus]


def pasos_por_clip(corpus):
    """Cuántos pasos de PASO_S segundos tiene un clip: 12 en TUSZ, 60 en CHB-MIT."""
    return int(round(clip_s(corpus) / PASO_S))


def n_frecuencias():
    """Cuántas frecuencias ve la red de cada paso: de 1 a 40 Hz, de 1 en 1 -> 40."""
    return int(FRECUENCIA_MAX_HZ - FRECUENCIA_MIN_HZ) // 1 + 1
