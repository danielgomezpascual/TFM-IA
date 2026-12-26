"""De dónde salen las falsas alarmas y qué se puede hacer SIN entrenar otro detector (F04.22.TUSZ, 2026-12-18).

    parametros.py -> todo lo que se fija ANTES de mirar.
    contar.py     -> contarlas mejor: paciente típico, concentración y primer minuto de cada fichero.
    medidas.py    -> qué dice el EEG en cada aviso, con las medidas ya guardadas en F04.17 y F04.18.TUSZ.
    rasgos.py     -> el "apellido" de cada falsa: arranque, artefacto, músculo, ritmo...
    aptitud.py    -> apto / no apto: si con un paciente suena demasiado al principio, se avisa.
    segunda.py    -> la segunda opinión, estilo ALARM-Net: un modelo pequeño que revisa cada aviso.
"""
