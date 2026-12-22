"""
Adaptador (F02.05): pasa la señal limpia de F02.02 a lo que entiende la red. Común a 🏥 TUSZ y 🧒 CHB-MIT.

Principio de diseño: los datos de cada corpus no dependen de la forma en que aprende la red. F02.02 de cada corpus
solo limpia y guarda la señal; este paquete la convierte en clips para la red. Si mañana cambia la red, solo
cambia el adaptador.

Imagen: fase_02_preparacion/img/que_hace_el_adaptador.png (la cadena del adaptador, paso a paso)

Módulos (uno por responsabilidad):
    parametros.py  -> duración del clip de cada corpus, paso de 1 s, frecuencias, mínimos, umbrales de marca y formato.
    canales.py     -> los 16 canales bipolares comunes: de dónde se sacan en cada corpus.
    agujas.py      -> quitar los pitidos de máquinas (filtro de muesca muy estrecho), solo donde F02.04.CHB lo pidió.
    cortes.py      -> dónde se corta cada tramo en clips (rejilla, arranque del filtro, clips cortos con relleno;
                      ⚡ de 🏥 TUSZ con solape: un clip cada 2 s con al menos 2 s de crisis).
    log_fft.py     -> la log-FFT de cada segundo de cada clip, SIN normalizar (NaN en el relleno).
    normalizacion.py -> las formas de normalizar al cargar los clips (Fase 3): ninguna, clip, clip_canal, paciente.
    tramo.py       -> el adaptador entero aplicado a un tramo (encadena los pasos anteriores en orden).
    disco.py       -> cómo se guardan los clips: un .npy por tramo (clips, pasos, 16, 40) en float16.
    progreso.py    -> apuntar y leer el progreso del bucle (para seguir donde se quedó si se para).
    reparto.py     -> qué clips caen en cada trozo de particiones_<corpus>.csv (y de los controles).
    dudosos.py     -> qué clips 💤 de 🏥 TUSZ tocan una posible punta-onda sin anotar (columna dudoso).

Todo trabaja con arrays de numpy y tablas de pandas (sin PyTorch): sirve igual para el TFM y para la demo.
"""
