"""Clasificación del tipo de crisis (Fase 4, 🏥 TUSZ).

Motivo para cambiar: que se añada o cambie una pieza de la clasificación.

Piezas (una responsabilidad cada una):
    parametros.py  las clases (las 4 de Tang y los tipos finos del anexo), qué tipos quedan fuera y las rutas
    crisis.py      una fila por crisis: su clase y el clip con el que se clasifica (el del inicio)
    recuentos.py   tablas de crisis y pacientes por clase, partición y pliegue
    pesos.py       el peso de cada clase al entrenar (para que las clases pequeñas cuenten igual)
    modelos.py     los modelos de la línea base (siempre CF, atajo de la duración, XGBoost con medidas)
    validacion.py  la validación cruzada por pliegues de paciente: cada crisis de train + dev se examina una vez
    metricas.py    F1 ponderada, F1 macro, nota por clase, matriz de confusión e intervalos por paciente
    red.py         la DCRNN de clasificación (el codificador de la detección y 4 salidas)
    entreno_red.py entrenar la red (4 clases, pesos de clase, parada temprana) y ponerle nota
    validacion_red.py  la red en los 5 pliegues, con 3 semillas y las notas guardadas en disco
    mezcla.py      la mezcla de dos modelos (media de sus probabilidades), p. ej. XGBoost + la red
    clip_ancho.py  volver a leer del EDF el clip de una crisis con filtro 0,5-100 Hz (deja el músculo) (F04.04)
    medidas_altas.py  las 96 medidas de 40-100 Hz de un clip ancho y su espectro medio (F04.04)
    clases.py      con cuántas clases se trabaja (4, o 3 con las CT dentro de GN) y cómo pasar de 4 a 3 (F04.05)
    almacen_altas.py  calcular las medidas altas de todas las crisis, guardarlas y volver a leerlas (F04.04)
    modelos_pliegue.py  los modelos de los 5 pliegues (XGBoost + red) guardados, para puntuar clips nuevos (F04.07-F04.08)
    detector_oficial.py las alarmas del detector oficial de la Fase 3 en 🟡 dev (rehechas) o 🟢 eval (leídas) (F04.07-F04.08)
    clips_desde_detector.py  las tres versiones del clip de cada crisis: neurólogo, rejilla del continuo y detector
    resultados_detector.py   cifras por versión, diferencias por parejas, embudo y su figura (F04.07-F04.08)
"""
