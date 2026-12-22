"""
Rondas de la validación de 🧒 CHB-MIT: en cada ronda, qué tramos van al EXAMEN y cuáles se pueden usar para ENTRENAR.

Motivo para cambiar: que cambie cómo se reparten los tramos entre entrenamiento y examen.

En sencillo (imagen: fase_02_preparacion/chbmit/img/dos_formas_de_examinar.png):
    Cada crisis útil de un paciente es un pliegue (F02.01.CHB). En la ronda k, el modelo se EXAMINA con el
    pliegue k (el ⏳ preictal de la crisis k y el bloque k de 💤 interictal) y se ENTRENA con el resto.

    Dos formas de hacerlo:
    - 'deja_una_fuera' (la principal, la habitual en CHB-MIT): se entrena con TODOS los demás pliegues, también
      los de crisis que llegan después.
    - 'solo_pasado' (comprobación extra, como en la vida real): solo se entrena con lo grabado ANTES del examen.
      Las primeras crisis se quedan sin examen, porque antes no hay bastantes crisis para aprender.

Franja de seguridad (imagen: fase_02_preparacion/chbmit/img/franja_de_seguridad.png):
    Los bloques de 💤 son seguidos en el tiempo, así que el final de un bloque de entrenamiento puede estar pegado
    al principio del bloque del examen. Y dos crisis útiles pueden estar muy seguidas, con sus ⏳ preictales a pocos
    minutos. Para que no se "chive" nada, se quita del entrenamiento todo lo que está a menos de GUARDA_S de
    cualquier trozo del examen, sea 💤 o ⏳ (lo hace emparejado_hora.lejos_del_examen()).
"""

import pandas as pd

ESQUEMAS = ('deja_una_fuera', 'solo_pasado')
ESQUEMA_PRINCIPAL = 'deja_una_fuera'
GUARDA_S = 30 * 60                  # franja de seguridad: 💤 de entrenamiento a menos de 30 min del examen, fuera
MIN_CRISIS_ENTRENO = 2              # con menos de 2 crisis para aprender, la ronda no se hace (solo_pasado)
CLASES_PREDICCION = ['preictal', 'interictal']


def rondas(tramos, esquema=ESQUEMA_PRINCIPAL, min_crisis_entreno=MIN_CRISIS_ENTRENO):
    """Reparte los tramos de cada paciente en rondas: examen (el pliegue k) y entrenamiento (lo demás).

    Parámetros:
        tramos: tramos_chbmit.csv de F02.01.CHB (columnas patient, clase, pliegue, t_inicio_s, t_fin_s...).
        esquema: 'deja_una_fuera' (principal) o 'solo_pasado' (solo lo anterior al examen).
        min_crisis_entreno: rondas con menos crisis para entrenar no se hacen.

    Devuelve:
        DataFrame con una fila por (paciente, ronda, tramo) y las columnas de tramos más 'esquema', 'ronda'
        (el pliegue que se examina) y 'papel' ('examen' o 'entreno'). Solo ⏳ preictal y 💤 interictal: el
        ⚡ ictal no entra en la predicción.
    """
    assert esquema in ESQUEMAS, f'esquema desconocido: {esquema}'
    usados = tramos[tramos.clase.isin(CLASES_PREDICCION) & tramos.pliegue.notna()]
    partes = []
    for paciente, t in usados.groupby('patient'):
        for k in sorted(t.pliegue.unique()):
            examen = t[t.pliegue == k]
            entreno = t[t.pliegue != k]
            if esquema == 'solo_pasado':
                entreno = entreno[entreno.t_fin_s <= examen.t_inicio_s.min()]     # solo lo grabado antes del examen
            if entreno[entreno.clase == 'preictal'].pliegue.nunique() < min_crisis_entreno:
                continue
            for papel, parte in (('examen', examen), ('entreno', entreno)):
                partes.append(parte.assign(esquema=esquema, ronda=int(k), papel=papel))
    return pd.concat(partes, ignore_index=True) if partes else usados.iloc[:0].assign(esquema=[], ronda=[], papel=[])
