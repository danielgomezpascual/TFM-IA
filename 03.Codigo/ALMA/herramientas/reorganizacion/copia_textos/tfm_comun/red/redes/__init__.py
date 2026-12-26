"""
Redes: cada tipo de red neuronal en su propio fichero (un solo motivo para cambiar: su arquitectura).

    cnn_gru.py       -> RedCNNGRU (y su CodificadorVentana): CNN por ventana de 4 s + GRU sobre las ventanas (F03.04).
    gru_segundos.py  -> RedGRUSegundos: GRU segundo a segundo, al estilo de Tang sin el grafo (F03.06).
    dcrnn.py         -> RedDCRNN (y sus piezas ConvolucionDifusion y CeldaDCGRU): la red de grafos de Tang (F03.08).
    gru_clip.py      -> RedGRUClip: GRU segundo a segundo sobre los clips de F02.05, con máscara de relleno (F03.04.CHB).
    dcrnn_clip.py    -> RedDCRNNClip (con su CodificadorDCRNN y la CabezaSiguiente del preentreno): la red de grafos
                        sobre los clips de F02.05 (F03.06 preentreno, F03.07.CHB).
    preentreno.py    -> RedPreentreno: RedGRUSegundos + decodificador que predice el futuro (F03.07).

Cada fichero lleva también su arquitectura por defecto (diccionario ARQUITECTURA...).
El catálogo de redes y crear_red están en red/modelo.py.
"""
