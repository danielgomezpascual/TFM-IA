"""
Dejar los clips listos para la red (F02.06 de cada corpus): el último paso de la Fase 2.

Motivo para cambiar: que cambie qué se arregla en los clips antes de entrenar.

Después del adaptador (F02.05) los clips ya tienen el formato de la red, pero F02.05 avisó de tres trampas
que la red podría aprender en vez del EEG. Este paquete las arregla SIN tocar los .npy: solo añade columnas
al reparto (reparto_final_<corpus>.csv), que es lo único que lee la Fase 3.

Imagen: fase_02_preparacion/tusz/img/tres_arreglos.png

Módulos (uno por responsabilidad):
    descartes.py         -> qué clips no se usan nunca (señal plana) y por qué (columnas usar y motivo).
    reserva.py           -> completar el 💤 de entrenamiento de un paciente con su 💤 de reserva.
    pesos.py             -> peso de cada clip al entrenar: en cada paciente, la clase positiva y el 💤 pesan lo mismo.
    relleno.py           -> que el relleno no delate la clase: cada 💤 de entrenamiento dura lo que un ⚡ del paciente.
    fuerza_ponderada.py  -> la fuerza de F02.04 (AUROC llevada a 0,5-1) teniendo en cuenta los pesos.

Todo trabaja con tablas de pandas (no lee la señal): es rápido y sirve igual para 🏥 TUSZ y 🧒 CHB-MIT.
"""
