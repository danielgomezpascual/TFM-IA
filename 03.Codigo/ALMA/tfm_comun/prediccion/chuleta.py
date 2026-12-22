"""
Auditoría de atajos con un "alumno tramposo": ¿puede una pista que NO viene del cerebro adivinar si un trozo es ⏳ preictal o 💤 interictal?

Motivo para cambiar: que cambie cómo se mide si una pista es un atajo (la chuleta, la nota o el semáforo).

En sencillo (imágenes: fase_02_preparacion/chbmit/img/que_es_un_atajo.png y la_chuleta.png):
    Un ATAJO es una pista fácil que acierta la clase sin entender nada. Como un alumno que no estudia el temario
    pero descubre que las preguntas impresas en papel azul siempre son "verdadero": saca buena nota en ese
    examen, pero no sabe nada. Si a una red le dejamos un atajo así (la hora del día, un pitido de una máquina...),
    lo aprenderá en vez de la crisis, y fuera del hospital fallará.

    Para saber si una pista es un atajo, se le da a un "alumno tramposo" que SOLO ve esa pista (nada del EEG):
        1. En cada ronda, con el ESTUDIO, se hace una CHULETA: se reparten los trozos en cajones según el valor
           de la pista y se apunta en cada cajón qué parte es ⏳ preictal (chuleta()).
        2. En el EXAMEN de esa ronda, cada trozo recibe la nota de su cajón (puntuar()).
        3. Se mide cómo de bien separa esa nota el ⏳ del 💤 del examen con el AUC (auc()):
               0,5 = como tirar una moneda (la pista no sirve) · 1 = acierta siempre (atajo perfecto).
        4. Semáforo (semaforo()), comparando con lo que se acierta POR CASUALIDAD en ese niño (techo_del_azar()):
           🟢 la pista no supera al azar · 🟡 lo supera, pero con AUC < UMBRAL_ATAJO · 🔴 lo supera y AUC ≥ UMBRAL_ATAJO.

    Se hace ronda a ronda, con el mismo estudio y el mismo examen de F02.03.CHB: así se mide lo que podría
    aprender la red de verdad, sin fugas.

    La pista 🎲 AZAR (un número al azar para cada trozo) es la referencia: dice cuánto "acierta" una pista que
    no sirve para nada, solo por casualidad. Cuánto baila el AUC por casualidad depende de cuántos trozos ⏳ y 💤
    haya (fórmula de Mann-Whitney, Hanley y McNeil 1982: rango_azar_teorico()): con pocos trozos ⏳ baila mucho y
    con muchos, poco. Por eso no basta un umbral fijo: se repite el azar VECES_AZAR veces con los datos reales y
    se toma su techo (el percentil PERCENTIL_AZAR) en cada niño. Una pista solo es sospechosa si pasa de ese techo.
"""

from statistics import NormalDist

import numpy as np
import pandas as pd

from tfm_comun.prediccion.emparejado_hora import PIEZA_S, trocear

# Pistas que se auditan: nombre de la columna -> (icono, qué es, en sencillo)
PISTAS = {
    'hora': ('🌙', 'hora del día', 'a qué hora del día empieza el trozo (0-24 h)'),
    'posicion': ('📍', 'posición en el fichero', 'en qué parte de su fichero EDF está el trozo (0 = al principio, 1 = al final)'),
    'pitido_db': ('📯', 'pitidos de máquina', 'cuánto sobresalen las agujas del niño (F02.02.CHB, §9) en el espectro del trozo (dB)'),
    'azar': ('🎲', 'azar (referencia)', 'un número al azar: no puede servir para nada; marca lo que se acierta por casualidad'),
}

N_CAJONES = 10            # cajones de la chuleta (por cuantiles del estudio)
CAJON_HORA_H = 2          # la hora va en cajones fijos de 2 h (12 cajones): 23:00 y 01:00 quedan cerca
UMBRAL_ATAJO = 0.70       # AUC desde aquí (y por encima del azar): 🔴 la pista sola separa bastante: es un atajo
# --- Umbral de casualidad: cuánto "acierta" una pista que no sirve para nada -----------------------------------
VECES_AZAR = 200          # repeticiones de la pista 🎲 para saber cuánto se acierta por casualidad en cada niño
PERCENTIL_AZAR = 95       # techo del azar: solo 1 de cada 20 repeticiones al azar llega hasta aquí
BANDA_AZAR = (2.5, 97.5)  # "lo normal del azar": el 95 % central de las repeticiones (banda gris de las figuras,
                          # rango teórico de rango_azar_teorico() y rango aceptable de la mediana del 🎲)
SEMILLA_AZAR = 0


def rango_azar_teorico(n_pre, n_inter, banda=BANDA_AZAR):
    """Entre qué AUC cae una pista que no sirve para nada, según la teoría (Hanley y McNeil, 1982).

    En sencillo: si la pista no distingue nada, su AUC vale de media 0,5 y baila alrededor con una desviación
        sqrt((n_pre + n_inter + 1) / (12 · n_pre · n_inter))
    (la del estadístico de Mann-Whitney). Con pocos trozos ⏳ baila mucho; con muchos, poco.
    Supone trozos independientes; los de un mismo tramo se parecen, así que el veredicto NO usa esta fórmula
    sino el azar repetido con los datos reales (techo_del_azar()). La fórmula sirve para entender el orden de magnitud.

    Devuelve:
        (bajo, alto): el rango que contiene la parte `banda` de los AUC al azar (por defecto, el 95 % central).
    """
    sd = np.sqrt((n_pre + n_inter + 1) / (12 * n_pre * n_inter))
    z = NormalDist().inv_cdf(banda[1] / 100)
    return float(0.5 - z * sd), float(0.5 + z * sd)


def rango_mediana_azar(repeticiones, banda=BANDA_AZAR):
    """Entre qué valores cae, por casualidad, la MEDIANA de los niños de la pista 🎲 (de techo_del_azar()).

    Cada repetición da una mediana entre niños; se toma su banda central. Sirve para comprobar que la pista 🎲
    real se porta como el azar, sin fijar a ojo un rango como 0,45-0,55.
    """
    return tuple(float(x) for x in np.nanpercentile(repeticiones.median(axis=1).to_numpy(), banda))


def piezas_por_ronda(particiones, pieza_s=PIEZA_S):
    """Todo lo de cada ronda en piezas de 5 min: el EXAMEN se trocea (en F02.03.CHB va entero); el ESTUDIO ya lo está.

    Las piezas del examen se cortan con trocear() desde el principio del tramo, igual que las del estudio, así
    que la misma pieza tiene el mismo (id_tramo, desde_s) en todas las rondas y su pista se calcula una sola vez.

    Devuelve:
        DataFrame con una fila por pieza y ronda: esquema, patient, ronda, papel, clase, file, id_tramo,
        desde_s, hasta_s, inicio_s (segundo del fichero donde empieza la pieza), duracion_s, hora.
    """
    columnas = ['esquema', 'patient', 'ronda', 'papel', 'clase', 'file', 'id_tramo', 'desde_s', 'hasta_s',
                'inicio_s', 'duracion_s', 'hora']
    examen = particiones[particiones.papel == 'examen']
    estudio = particiones[particiones.papel == 'estudio']
    # 1) Examen: cada tramo entero (desde_s = 0) se parte en piezas; trocear() necesita la hora de inicio
    examen_piezas = trocear(examen.drop(columns=['desde_s', 'hasta_s']).assign(hora_inicio=examen.hora), pieza_s)
    # 2) Estudio: sus piezas ya tienen el inicio de la pieza en el fichero (inicio_s)
    piezas = pd.concat([examen_piezas[columnas], estudio[columnas]], ignore_index=True)
    piezas['ronda'] = piezas.ronda.astype(int)
    return piezas


def posicion_en_fichero(piezas, duracion_fichero):
    """Dónde cae el centro de cada pieza dentro de su fichero EDF: 0 = al principio, 1 = al final.

    Parámetros:
        piezas: con 'file', 'inicio_s' (segundo del fichero donde empieza la pieza) y 'duracion_s'.
        duracion_fichero: Serie {file: duración del EDF en segundos} (de edfs_chbmit.csv, F01.01.CHB).
    """
    centro = piezas.inicio_s + piezas.duracion_s / 2
    return (centro / piezas.file.map(duracion_fichero)).clip(0, 1)


def azar(piezas, semilla=SEMILLA_AZAR):
    """Un número al azar (0-1) para cada pieza, el MISMO en todas las rondas (como una pista de verdad): la pista 🎲."""
    unicas = piezas[['id_tramo', 'desde_s']].drop_duplicates()
    valores = pd.Series(np.random.default_rng(semilla).random(len(unicas)),
                        index=pd.MultiIndex.from_frame(unicas))
    return valores.reindex(pd.MultiIndex.from_frame(piezas[['id_tramo', 'desde_s']])).to_numpy()


def _cajones(valores, pista):
    """Bordes de los cajones de la chuleta, sacados SOLO del estudio. La hora, en cajones fijos de 2 h."""
    if pista == 'hora':
        return np.arange(0, 24 + CAJON_HORA_H, CAJON_HORA_H, dtype=float)
    bordes = np.unique(np.nanquantile(valores, np.linspace(0, 1, N_CAJONES + 1)))
    if len(bordes) < 2:                                  # todos los valores iguales: un solo cajón
        bordes = np.array([bordes[0] - 1, bordes[0] + 1])
    return bordes


def _cajon(valores, bordes):
    """En qué cajón cae cada valor (lo que queda fuera de los bordes va al primero o al último)."""
    return np.clip(np.searchsorted(bordes, valores, side='right') - 1, 0, len(bordes) - 2)


def chuleta(valores, es_preictal, pista):
    """La chuleta del alumno tramposo, hecha con el ESTUDIO de una ronda.

    Qué hace:
        Reparte los valores de la pista en cajones y apunta, en cada cajón, qué parte de los trozos es ⏳ preictal.
        Se suma 1 trozo de cada clase a cada cajón para que un cajón casi vacío no diga "100 %" (suavizado).

    Parámetros:
        valores: la pista de cada trozo del estudio. es_preictal: True/False de cada trozo. pista: nombre (PISTAS).

    Devuelve:
        (bordes, parte_preictal): los bordes de los cajones y, para cada cajón, la parte de ⏳ (0-1).
    """
    valores, es_preictal = np.asarray(valores, dtype=float), np.asarray(es_preictal, dtype=bool)
    bordes = _cajones(valores, pista)
    cajon = _cajon(valores, bordes)
    n_cajones = len(bordes) - 1
    pre = np.bincount(cajon[es_preictal], minlength=n_cajones)
    total = np.bincount(cajon, minlength=n_cajones)
    return bordes, (pre + 1) / (total + 2)


def puntuar(valores, bordes, parte_preictal):
    """Nota de cada trozo del EXAMEN: la parte de ⏳ que tenía su cajón en la chuleta (0-1)."""
    return parte_preictal[_cajon(np.asarray(valores, dtype=float), bordes)]


def auc(nota, es_preictal):
    """AUC: probabilidad de que un trozo ⏳ al azar tenga más nota que un trozo 💤 al azar (empates = medio).

    En sencillo: 0,5 = la nota no distingue nada (una moneda) · 1 = todos los ⏳ por encima de todos los 💤.
    Se calcula con los rangos (Mann-Whitney), sin librerías extra. Devuelve NaN si falta alguna de las dos clases.
    """
    nota, es_preictal = np.asarray(nota, dtype=float), np.asarray(es_preictal, dtype=bool)
    n_pre, n_inter = es_preictal.sum(), (~es_preictal).sum()
    if n_pre == 0 or n_inter == 0:
        return np.nan
    rangos = pd.Series(nota).rank(method='average').to_numpy()
    return (rangos[es_preictal].sum() - n_pre * (n_pre + 1) / 2) / (n_pre * n_inter)


def semaforo(valor, techo_azar):
    """🟢 la pista no supera al azar · 🟡 lo supera, AUC < UMBRAL_ATAJO (vigilar) · 🔴 lo supera y AUC ≥ UMBRAL_ATAJO (atajo).
    ⚪ sin dato (p. ej. un niño sin pitidos)."""
    if pd.isna(valor) or pd.isna(techo_azar):
        return '⚪'
    if valor <= techo_azar:
        return '🟢'
    return '🔴' if valor >= UMBRAL_ATAJO else '🟡'


def auditar(piezas, pista):
    """Pasa la prueba del alumno tramposo con una pista, ronda a ronda.

    Parámetros:
        piezas: salida de piezas_por_ronda() con una columna más, la de la pista (NaN = sin dato: no se usa).
        pista: nombre de esa columna.

    Devuelve:
        (por_ronda, notas):
            por_ronda: una fila por ronda: patient, ronda, auc (de esa ronda), piezas de examen ⏳ y 💤.
            notas: las piezas del examen con su nota, para juntar todas las rondas de un niño (auc_por_paciente()).
    """
    filas, notas = [], []
    for (paciente, k), g in piezas[piezas[pista].notna()].groupby(['patient', 'ronda']):
        estudio, examen = g[g.papel == 'estudio'], g[g.papel == 'examen']
        if estudio.empty or examen.empty:
            continue
        bordes, parte = chuleta(estudio[pista], estudio.clase == 'preictal', pista)
        nota = puntuar(examen[pista], bordes, parte)
        es_pre = (examen.clase == 'preictal').to_numpy()
        filas.append({'patient': paciente, 'ronda': int(k), 'pista': pista, 'auc': auc(nota, es_pre),
                      'piezas_pre': int(es_pre.sum()), 'piezas_inter': int((~es_pre).sum())})
        notas.append(examen[['patient', 'ronda', 'clase', 'id_tramo', 'desde_s']].assign(pista=pista, nota=nota))
    vacio = pd.DataFrame(columns=['patient', 'ronda', 'pista', 'auc', 'piezas_pre', 'piezas_inter'])
    return (pd.DataFrame(filas) if filas else vacio), (pd.concat(notas, ignore_index=True) if notas else None)


def auc_por_paciente(notas):
    """AUC de cada niño juntando las notas de TODAS sus rondas (más trozos ⏳ que en una ronda sola: más fiable)."""
    return notas.groupby('patient').apply(lambda g: auc(g.nota, g.clase == 'preictal'), include_groups=False)


def techo_del_azar(piezas, veces=VECES_AZAR, percentil=PERCENTIL_AZAR, semilla=SEMILLA_AZAR):
    """Cuánto "acierta" la pista 🎲 por pura casualidad en cada niño: se repite `veces` veces y se toma el percentil.

    Qué hace:
        Cada repetición da un número al azar a cada pieza (el mismo en todas las rondas, como una pista de verdad),
        pasa la prueba del alumno tramposo (auditar()) y guarda el AUC de cada niño.

    Devuelve:
        (techo, repeticiones): Serie {paciente: AUC que solo supera el azar 1 de cada 20 veces} y la tabla con
        el AUC de cada repetición (filas) y niño (columnas), para dibujar la banda del azar.
    """
    unicas = piezas[['id_tramo', 'desde_s']].drop_duplicates()
    generador = np.random.default_rng(semilla)
    repeticiones = []
    for _ in range(veces):
        valores = unicas.assign(_azar=generador.random(len(unicas)))
        con_azar = piezas.merge(valores, on=['id_tramo', 'desde_s'], how='left')
        repeticiones.append(auc_por_paciente(auditar(con_azar, '_azar')[1]))
    repeticiones = pd.DataFrame(repeticiones).reset_index(drop=True)
    return repeticiones.quantile(percentil / 100), repeticiones
