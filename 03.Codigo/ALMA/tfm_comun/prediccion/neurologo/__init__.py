"""
Lo que miraría un neurólogo en los minutos de antes (F03.14.CHB): puntas y la zona donde empiezan las crisis de cada niño.

Módulos (uno por responsabilidad):
    parametros.py -> qué es una punta, cómo se busca la zona y las versiones (fijados ANTES de mirar)
    puntas.py     -> encontrar puntas en la señal sin confundirlas con músculo, parpadeos o electrodos sueltos
    almacen.py    -> contar las puntas de todos los EDF y guardarlas; leer los minutos de un niño
    foco.py       -> la zona de inicio de cada niño, aprendida de sus crisis de estudio
    medidas.py    -> las 6 medidas de cada clip
    ver_puntas.py -> dibujar unas cuantas puntas al azar, para comprobar el contador a ojo
    examen.py     -> el examen de F03.02.CHB con medidas que cambian en cada ronda
Las ideas salen de un agente que hace de neurólogo (herramientas/agentes/neurologo_eeg.md), no de un médico.
"""
