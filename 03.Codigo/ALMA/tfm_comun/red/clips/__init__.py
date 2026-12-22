"""
Clips para la red (F02.07): del reparto final de F02.06 a los lotes que entran en la red. Común a 🏥 TUSZ y 🧒 CHB-MIT.

Motivo para cambiar: que cambie cómo se cargan los clips o cómo se monta un lote.

Imagen: fase_03/img/del_reparto_al_lote.png

    reparto_final_<corpus>.csv (F02.06) ──► elegir filas ──► leer sus clips (.npy de F02.05) a la memoria
        ──► en cada lote: recortar el relleno, normalizar, (reflejar) ──► x, máscara, etiqueta y peso

Módulos (uno por responsabilidad):
    reparto_final.py -> leer reparto_final_<corpus>.csv y elegir las filas para entrenar o examinar.
    carga.py         -> leer de disco los clips de unas filas, en su orden (un .npy por tramo, F02.05).
    espejo.py        -> el reflejo izquierda <-> derecha de los 16 canales comunes.
    normalizar.py    -> las cuatro formas de normalizar de F02.05, pero en PyTorch y lote a lote.
    en_memoria.py    -> ClipsEnMemoria: guarda los clips de un conjunto y sirve sus lotes (y el orden de cada época).
                        Opcional (🏥 TUSZ): segunda entrada con lo normal del paciente y copias debilitadas
                        (tfm_comun/fondo_paciente/, F02.05.TUSZ).

Los clips están en disco SIN normalizar (F02.05): la normalización se elige aquí, al servir cada lote.
"""
