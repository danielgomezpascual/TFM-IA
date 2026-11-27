"""
🧒 CHB-MIT: leer el corpus (EDF, crisis, canales, dónde está cada fichero, pacientes).

Módulos: edf.py, anotaciones.py, resumen.py, canales.py, ficheros.py, pacientes.py,
         tramo.py (leer un tramo de tiempo de un paciente aunque ocupe varios EDF),
         preprocesado.py (la cadena común aplicada a un EDF de CHB-MIT: preprocesar_raw, F02.02.CHB)
Las funciones que también tiene 🏥 TUSZ (tfm_comun/dataset/tusz/) se llaman igual
(leer_edf, crisis_del_fichero, a_anotaciones_mne, buscar_edf, indice_edf), para poder cambiar
de corpus sin tocar el resto del código.

Diferencias con TUSZ que conviene tener presentes:
    - No hay particiones (train/dev/eval): se valida por paciente, dejando fuera una crisis cada vez.
    - Las crisis no tienen tipo anotado: todas salen como 'seiz'.
    - Los ficheros de un paciente son casi seguidos (horas o días de grabación), así que se puede
      saber cuánto tiempo pasa entre crisis aunque estén en ficheros distintos (resumen.py).
"""
