"""Clases de la clasificación de tipos de crisis (Fase 5) y dónde se guardan sus datos.

Motivo para cambiar: que cambien las clases, los tipos que quedan fuera o las carpetas de la Fase 5.

Clases principales: las 4 de Tang et al. (2022), que juntan tipos que el EEG casi no distingue:
    CF  focales combinadas     = fnsz + cpsz + spsz   (se diferencian por la consciencia, no por el EEG)
    GN  generalizadas no espec. = gnsz
    AB  ausencias               = absz
    CT  tónicas combinadas      = tnsz + tcsz          (se parecen en la señal y hay pocas)
mysz queda fuera (2 crisis de un solo paciente en v2.0.6), como en Tang.

Frecuencias altas (F05.04): las CT vuelven a leerse del EDF con un filtro ancho (0,5-100 Hz) que deja el músculo.
Anexo exploratorio (F05.06): 5 tipos finos con bastantes pacientes para la validación cruzada.
"""

from tfm_comun.entorno.rutas import carpeta_corpus

# Las 4 clases de Tang, en el orden en que salen en tablas y figuras
CLASES_TANG = ['CF', 'GN', 'AB', 'CT']
CLASE_TANG_DE_TIPO = {
    'fnsz': 'CF', 'cpsz': 'CF', 'spsz': 'CF',
    'gnsz': 'GN',
    'absz': 'AB',
    'tnsz': 'CT', 'tcsz': 'CT',
}
NOMBRE_CLASE_TANG = {
    'CF': 'focales combinadas', 'GN': 'generalizadas no específicas',
    'AB': 'ausencias', 'CT': 'tónicas combinadas',
}
# Icono del grupo de inicio de cada clase (los de iconos.ICONO_GRUPO), siempre con el nombre al lado
ICONO_CLASE_TANG = {'CF': '♦️', 'GN': '🔷', 'AB': '🔹', 'CT': '🔷'}

TIPOS_FUERA = ['mysz']                                       # sin clase de Tang
TIPOS_ANEXO = ['fnsz', 'cpsz', 'gnsz', 'absz', 'tcsz']        # anexo de tipos finos (F05.06), en este orden

# Avisos de los recuentos
MIN_CRISIS_PLIEGUE = 5        # menos crisis de una clase en un pliegue -> aviso (la cifra de ese pliegue baila mucho)
MAX_PESO_UN_PACIENTE = 0.30   # si un solo paciente aporta más de esta parte de una clase -> aviso

CARPETA_DATOS = '01_datos'


def con_icono_tang(clase):
    """'AB' -> 'AB (🔹) ausencias'."""
    return f'{clase} ({ICONO_CLASE_TANG[clase]}) {NOMBRE_CLASE_TANG[clase]}'


def carpeta_datos(corpus='tusz'):
    """outputs/fase_05_clasificacion/<corpus>/01_datos"""
    return carpeta_corpus(5, corpus) / CARPETA_DATOS


def ruta_crisis_clasificacion(corpus='tusz'):
    """Una fila por crisis con su clase y su clip de inicio (la entrada de F05.02 en adelante)."""
    return carpeta_datos(corpus) / f'crisis_clasificacion_{corpus}.csv'


def ruta_clips_clasificacion(corpus='tusz'):
    """Todos los clips de esas crisis (para usar más clips por crisis en un peldaño posterior)."""
    return carpeta_datos(corpus) / f'clips_clasificacion_{corpus}.csv'


# ---------------------------------------------------------------------------------------------------------------
# Línea base de clasificación (F05.02.TUSZ). Todo fijado ANTES de mirar los resultados.
# ---------------------------------------------------------------------------------------------------------------
CARPETA_LINEA_BASE = '02_linea_base'

# Medidas: las 160 de F04.02.TUSZ (nivel y variación de 5 bandas en 16 canales), sin normalizar, como allí.
# Se calculan solo con los segundos reales del clip: el relleno va con NaN y no cuenta (linea_base/medidas_clip.py).
NORMALIZACION_CLASIFICACION = 'ninguna'

# XGBoost: ajustes fijos y prudentes (unas 2.000 crisis para aprender; no se buscan los mejores para no inflar la nota)
AJUSTES_XGBOOST_CLASIFICACION = {'max_depth': 3, 'n_estimators': 300, 'learning_rate': 0.05}
SEMILLA_CLASIFICACION = 42

# Intervalos de confianza: se sortean PACIENTES (no crisis) con reemplazo, como en la Fase 4
VECES_INTERVALO_CLASIFICACION = 1000
NIVEL_INTERVALO_CLASIFICACION = 0.95

# Los modelos que se comparan (cada uno, en todos los pliegues)
MODELOS_LINEA_BASE = {
    'siempre_CF': 'dice siempre la clase más grande (CF): la nota que se saca sin aprender nada',
    'atajo_duracion': 'XGBoost que solo ve cuántos segundos reales tiene el clip (sin la onda): el techo del atajo',
    # (2026-12-04, después de mirar) el atajo se juzga con la AUC de AB, no con la F1 macro: con los pesos de clase,
    # un modelo de un solo número dice CT a casi todos los clips de 12 s y su F1 macro sale por debajo del azar.
    'xgboost_medidas': 'XGBoost con las 160 medidas de la onda (el de verdad)',
}
MODELO_PRINCIPAL = 'xgboost_medidas'
MODELO_ATAJO = 'atajo_duracion'
CIFRA_ATAJO = 'AUC AB'          # con qué cifra se mira si el XGBoost gana al atajo (§8 de F05.02)
CIFRA_DECISION = 'F1 macro'     # con qué cifra se decide entre modelos (la red tiene que ganar aquí)

# Tang et al. (2022), F1 ponderada con 4 clases y clips de 12 s (tabla 2 del paper; comprobar con el PDF antes de citar).
# NO es comparable de forma directa: TUSZ v1.5.2, examen = dev oficial, 19 electrodos y clip desde 2 s antes del inicio.
TANG_F1_PONDERADA_12S = {
    'Dense-CNN': 0.576, 'LSTM': 0.652, 'CNN-LSTM': 0.633,
    'Dist-DCRNN sin preentrenar': 0.703, 'Corr-DCRNN sin preentrenar': 0.710,
    'Dist-DCRNN preentrenada': 0.746, 'Corr-DCRNN preentrenada': 0.723,
}

# Crisis de cada clase en el examen de Tang (su test = dev oficial de v1.5.2). Sirve para recalcular nuestra F1 ponderada
# con SU reparto de clases: la F1 ponderada depende mucho de cuánto pesa CF (aquí el 72 %, en su test el 57 %).
TANG_CRISIS_TEST = {'CF': 297, 'GN': 114, 'AB': 49, 'CT': 61}


def carpeta_linea_base(corpus='tusz'):
    """outputs/fase_05_clasificacion/<corpus>/02_linea_base"""
    return carpeta_corpus(5, corpus) / CARPETA_LINEA_BASE


# ---------------------------------------------------------------------------------------------------------------
# DCRNN de clasificación (F05.03.TUSZ). Todo fijado ANTES de mirar los resultados de la red.
# ---------------------------------------------------------------------------------------------------------------
CARPETA_DCRNN = '03_dcrnn'

# La red: el mismo codificador que la DCRNN de detección (F04.05.TUSZ, red/redes/dcrnn_clip.py) y, al final, como
# Tang en clasificación: la memoria de cada canal en el último segundo con señal, el máximo de los 16 canales y una
# capa que da las 4 notas. Dropout 0,5 (el de Tang para clasificar).
ARQUITECTURA_DCRNN_CLASIFICACION = {'memoria': 64, 'capas': 2, 'k_difusion': 2, 'dropout': 0.5}

# Entrenamiento (Tang para clasificar: lr 3e-4). Hay ~1.700 crisis para aprender en cada pliegue: lotes pequeños y
# más épocas que en la detección. Se para con la pérdida (con pesos de clase) de los pacientes de validación: es más
# estable que la F1 con tan pocos pacientes.
ENTRENO_CLASIFICACION = {'epocas_max': 60, 'paciencia': 10, 'tamano_lote': 64, 'lr': 3e-4, 'weight_decay': 1e-2,
                         'reflejo': 0.5}
FRACCION_VALIDACION_CLASIFICACION = 0.10   # pacientes del entrenamiento que solo sirven para saber cuándo parar
NORMALIZACION_RED_CLASIFICACION = 'global'  # la que ganó en F04.05.TUSZ (d0); media y desviación del entrenamiento
SEMILLAS_CLASIFICACION = (0, 1, 2)          # la nota de cada crisis es la media de las 3 redes

# Peldaños, un cambio cada uno (todos con los mismos pliegues):
#   c0_cero        DCRNN desde cero, clip de 12 s desde el inicio de la crisis.
#   c1_4s          c0 viendo solo los 4 PRIMEROS segundos de cada crisis. Casi ninguna crisis dura menos de 4 s, así
#                  que ya no hay relleno que delate a las ausencias: es el control del atajo de la duración en la red.
#   c2_preentrenada  c0 empezando con el codificador preentrenado sin etiquetas con normalización global
#                  (F04.05.TUSZ, d3). Tang vio que el preentreno ayudaba sobre todo a CT. Ojo: el preentreno vio el
#                  EEG (sin etiquetas) de pacientes de 🔵 train, así que también se da su cifra solo con los pacientes
#                  que no vio (los de 🟡 dev).
# Se elige por F1 macro en los pliegues; si dos están a menos de EMPATE_CLASIFICACION, gana el más sencillo (el
# primero de la lista). Para quedarse con la red, tiene que ganar a la línea base XGBoost (F05.02.TUSZ) por parejas.
PELDANOS_CLASIFICACION = {
    'c0_cero': {'segundos_max': None, 'preentreno': False},
    'c1_4s': {'segundos_max': 4, 'preentreno': False},
    'c2_preentrenada': {'segundos_max': None, 'preentreno': True},
}
EMPATE_CLASIFICACION = 0.01

# ---------------------------------------------------------------------------------------------------------------
# Mezcla XGBoost + red (F05.03.TUSZ §8b). ⚠️ AÑADIDO DESPUÉS DE MIRAR (2026-12-04).
# ---------------------------------------------------------------------------------------------------------------
# La red elegida (c2_preentrenada) empató con XGBoost en F1 macro, pero cada uno acierta en sitios distintos: la red
# encuentra casi todas las ausencias (AB) y se pasa diciendo AB; XGBoost es más prudente. Se prueba la misma receta que
# el detector de F04.10.TUSZ: la media de las probabilidades de los dos, con el peso FIJO 50/50 (no se busca el mejor
# peso, para no inflar la cifra). Sin entrenar nada: se mezclan las notas ya guardadas.
# Regla, fijada antes de calcularla en el notebook:
#   - se queda la mezcla si gana a XGBoost por parejas en F1 macro (intervalo entero por encima de 0) con todas las crisis
#   - y NO pierde con claridad frente a XGBoost en los pacientes que el preentreno no vio (intervalo entero por debajo
#     de 0); si la red no lleva preentreno, este segundo paso no hace falta.
PESO_RED_MEZCLA_CLASIFICACION = 0.5
NOMBRE_MEZCLA_CLASIFICACION = 'mezcla_xgb_red'
CIFRAS_MEZCLA_CLASIFICACION = ['F1 macro', 'exactitud equilibrada', 'F1 ponderada']


def carpeta_dcrnn(corpus='tusz'):
    """outputs/fase_05_clasificacion/<corpus>/03_dcrnn"""
    return carpeta_corpus(5, corpus) / CARPETA_DCRNN


# ---------------------------------------------------------------------------------------------------------------
# Frecuencias altas (F05.04.TUSZ). Todo fijado ANTES de mirar los resultados (2026-12-04).
# ---------------------------------------------------------------------------------------------------------------
# Por qué: F02.02.TUSZ filtra a 0,5-40 Hz para la DETECCIÓN (por encima, sobre todo músculo = ruido). Pero en una crisis
# tónica (CT) el cuerpo se pone rígido y el músculo ES la crisis: esa actividad rápida (40-100 Hz) es lo que más la
# distingue, y ni XGBoost ni la red la han visto nunca. Tang et al. (2022) usan hasta 100 Hz.
# Qué se hace: volver a leer del EDF solo el clip de 12 s de cada crisis (el mismo de F05.01), con un filtro ancho, y
# sacar medidas de las frecuencias altas. No se repite F02.02 ni nada de la Fase 4: solo afecta a la clasificación.
CARPETA_FRECUENCIAS_ALTAS = '04_frecuencias_altas'

# El filtro ancho: el mismo tipo que F02.02 (Butterworth de orden 4, causal), pero hasta 100 Hz. Con la señal a
# 256 Hz se puede llegar hasta 128 Hz; 100 Hz es lo que usa Tang. La red eléctrica de EE. UU. (60 Hz) y su
# armónico (120 Hz) se quitan con dos muescas.
BANDA_ANCHA_HZ = (0.5, 100)
ORDEN_BANDA_ANCHA = 4
NOTCHES_ANCHOS_HZ = (60, 120)
CALIDAD_NOTCH_ANCHO = 30
CALENTAR_FILTRO_S = 10      # se leen 10 s antes del clip para que el filtro arranque "caliente" (como en F02.02)

# Las medidas nuevas (por canal, con la FFT de cada segundo, como la log-FFT de F02.05):
#   nivel      cuánta potencia tiene la banda, de media en el clip (log10)
#   variacion  cuánto sube y baja de un segundo a otro
#   cociente   nivel de la banda MENOS nivel de 1-30 Hz: cuánto músculo hay "para lo que hay de cerebro". No depende
#              del volumen general del equipo (si un equipo graba todo más fuerte, sube igual arriba y abajo).
# Las bandas saltan 58-62 Hz (la muesca de la red eléctrica).
BANDA_REFERENCIA_HZ = (1, 30)
BANDAS_ALTAS_HZ = {'gamma_alta': (40, 58), 'muy_rapida': (62, 100)}
MEDIDAS_ALTAS = ('nivel', 'variacion', 'cociente')     # 3 medidas × 2 bandas × 16 canales = 96 medidas nuevas
FRECUENCIA_MAX_ESPECTRO_HZ = 110                       # hasta dónde se guarda el espectro medio (para la figura)

# Peldaños (XGBoost con los mismos ajustes de F05.02, los mismos pliegues; un cambio cada uno):
#   x0_actual     XGBoost con las 160 medidas de 1-40 Hz (F05.02.TUSZ, leído tal cual)
#   x1_altas      x0 + las 96 medidas de frecuencias altas
#   atajo_equipo  CONTROL: XGBoost que solo ve el EQUIPO (carpeta de montaje del EDF y frecuencia de muestreo).
#                 El músculo y el ruido rápido dependen mucho del equipo: si el equipo solo ya reconociera las CT, la
#                 mejora de x1 podría ser el equipo y no la crisis.
PELDANOS_FRECUENCIAS_ALTAS = {
    'x0_actual': 'XGBoost con las 160 medidas de 1-40 Hz (F05.02.TUSZ)',
    'x1_altas': 'x0 + 96 medidas de 40-100 Hz (nivel, variación y cociente frente a 1-30 Hz)',
    'atajo_equipo': 'control: XGBoost que solo ve el equipo (montaje del EDF y frecuencia de muestreo)',
}
PELDANO_BASE_ALTAS = 'x0_actual'
PELDANO_NUEVO_ALTAS = 'x1_altas'
PELDANO_EQUIPO = 'atajo_equipo'

# Regla para quedarse con las medidas nuevas, fijada antes de mirar (por parejas, sorteando pacientes):
#   - x1 gana a x0 en F1 macro (intervalo entero por encima de 0), O
#   - x1 gana a x0 en AUC de CT (intervalo entero por encima de 0) Y no pierde con claridad en F1 macro
#     (el intervalo no queda entero por debajo de 0).
# Si se quedan, el modelo de clasificación pasa a ser la mezcla 50/50 de x1 con la misma red de F05.03.TUSZ
# (c2_preentrenada), siempre que esa mezcla no pierda con claridad en F1 macro frente a la mezcla actual.
CIFRAS_PAREJAS_ALTAS = ['F1 macro', 'AUC CT', 'exactitud equilibrada', 'F1 ponderada']   # (diferencia() no admite la F1 de una clase)
NOMBRE_MEZCLA_ALTAS = 'mezcla_altas_red'


def carpeta_frecuencias_altas(corpus='tusz'):
    """outputs/fase_05_clasificacion/<corpus>/04_frecuencias_altas"""
    return carpeta_corpus(5, corpus) / CARPETA_FRECUENCIAS_ALTAS


# ---------------------------------------------------------------------------------------------------------------
# Tres clases (F05.05.TUSZ). Decidido el 2026-12-05, después de F05.04: las CT no se reconocen con ningún modelo
# (12 pacientes; su firma muscular se confunde con las ausencias). Se agrupan en GN, porque las tónicas y las
# tónico-clónicas son de inicio generalizado: las 3 clases son los grupos de inicio del TFM (♦️ / 🔷 / 🔹).
# ---------------------------------------------------------------------------------------------------------------
CARPETA_TRES_CLASES = '05_tres_clases'
CLASES_3 = ['CF', 'GN', 'AB']
CLASE_3_DE_TANG = {'CF': 'CF', 'GN': 'GN', 'AB': 'AB', 'CT': 'GN'}
TIPOS_CT = ['tnsz', 'tcsz']          # las tónicas, para mirarlas aparte dentro de GN

# Los modelos (mismos ajustes, pliegues y semillas que F05.02-F05.03; solo cambia que hay 3 clases):
#   x3_xgboost   XGBoost con las 160 medidas (F05.02)
#   r3_red       la red elegida en F05.03 (DCRNN preentrenada), con 3 salidas en vez de 4
#   mezcla_3     la mezcla 50/50 de los dos (F05.03): el MODELO DE CLASIFICACIÓN, salvo que uno de los dos le gane
#                con claridad en F1 macro (regla fijada antes de mirar)
#   ct_juntada_despues  COMPARACIÓN: la mezcla de 4 clases de F05.03 con la probabilidad de CT sumada a GN, sin
#                reentrenar. ¿Ayuda entrenar ya con 3 clases?
NOMBRE_XGB_3 = 'x3_xgboost'
NOMBRE_RED_3 = 'r3_red'
NOMBRE_MEZCLA_3 = 'mezcla_3'
NOMBRE_JUNTADA_DESPUES = 'ct_juntada_despues'
CIFRAS_PAREJAS_3 = ['F1 macro', 'exactitud equilibrada', 'F1 ponderada', 'AUC GN', 'AUC AB']

# Ausencias y equipo (F05.04 §9): 67 de las 69 AB se grabaron con este montaje. Se repiten las cifras de AB solo
# dentro de él: ahí el equipo ya no puede delatarlas.
MONTAJE_AB = '02_tcp_le'


def carpeta_tres_clases(corpus='tusz'):
    """outputs/fase_05_clasificacion/<corpus>/05_tres_clases"""
    return carpeta_corpus(5, corpus) / CARPETA_TRES_CLASES


# ---------------------------------------------------------------------------------------------------------------
# Anexo de tipos finos (F05.06.TUSZ). Exploratorio: la cifra principal es la de 3 clases (F05.05).
# ---------------------------------------------------------------------------------------------------------------
# Los 5 tipos con bastantes pacientes (TIPOS_ANEXO); fuera tnsz (16 crisis), spsz (7) y mysz (2). Mismos modelos,
# pliegues, ajustes y semillas que F05.05: XGBoost, la red elegida en F05.03 con 5 salidas y su mezcla 50/50.
# Qué se espera (dicho ANTES de mirar): fnsz y cpsz se confunden mucho entre sí, porque las separa la consciencia del
# paciente, no el EEG; absz se reconoce bien; gnsz se confunde con las focales, como en F05.05.
CARPETA_ANEXO = '06_anexo_tipos'
NOMBRE_XGB_ANEXO = 'a_xgboost'
NOMBRE_RED_ANEXO = 'a_red'
NOMBRE_MEZCLA_ANEXO = 'a_mezcla'
PAREJAS_CONFUSION = [('fnsz', 'cpsz'), ('gnsz', 'tcsz')]      # parejas que se miran aparte (§8)


def carpeta_anexo(corpus='tusz'):
    """outputs/fase_05_clasificacion/<corpus>/06_anexo_tipos"""
    return carpeta_corpus(5, corpus) / CARPETA_ANEXO


# ---------------------------------------------------------------------------------------------------------------
# Los modelos de cada pliegue, guardados (F05.07.TUSZ en adelante). Fijado el 2026-12-09.
# ---------------------------------------------------------------------------------------------------------------
# Hasta F05.06 solo se guardaban las NOTAS de la validación cruzada, no los modelos. Para poner nota a clips nuevos
# (los del detector en F05.07 y los de 🟢 eval en F05.08) hacen falta los modelos de los 5 pliegues de mezcla_3:
#   - XGBoost: no se guarda; es determinista (semilla 42) y se vuelve a entrenar IGUAL en segundos.
#   - la red: se vuelve a entrenar con la MISMA receta y la misma huella que en F05.05 y esta vez se guardan sus pesos
#     (modelos_pliegue/), para que F05.08 los lea sin entrenar otra vez.
# Se comprueba que dan las mismas notas que guardó F05.05 (XGBoost idéntico; la red, casi: la GPU puede mover algún
# decimal lejano).
CARPETA_MODELOS_PLIEGUE = 'modelos_pliegue'
MAX_DIFERENCIA_XGB = 1e-5         # diferencia máxima de probabilidad con F05.05 para dar XGBoost por el mismo
MIN_IGUALES_RED = 0.98            # parte mínima de crisis en que la red vuelve a elegir la misma clase que en F05.05


# ---------------------------------------------------------------------------------------------------------------
# Clasificar desde el detector (F05.07.TUSZ). Fijado el 2026-12-09, ANTES de mirar.
# ---------------------------------------------------------------------------------------------------------------
# Pregunta: ¿cuánto empeora la clasificación cuando el clip lo elige el DETECTOR y no el neurólogo?
# Solo con las crisis de 🟡 dev: el detector oficial (F04.10 + F04.08.TUSZ) aprendió con 🔵 train y el clasificador de
# cada pliegue no vio al paciente. Las de 🔵 train no sirven: el detector las vio al aprender.
# Tres versiones del clip de cada crisis, de más ayuda a menos (las tres con el modelo mezcla_3 de su pliegue):
#   neurologo  el de F05.01: empieza justo donde el neurólogo marca el inicio y se corta donde marca el final (relleno)
#   rejilla    el clip de 12 s del examen en continuo (F04.06) donde cae el inicio marcado: ya no está alineado ni
#              recortado, pero aún se sabe dónde empieza la crisis. Separa el efecto "clip sin recortar" del detector.
#   detector   el clip con el que salta la PRIMERA alarma del detector oficial que toca la crisis (como en la demo).
#              Si el detector no ve la crisis, no hay clip: "sin clasificar".
#   detector_max  ⚠️ añadida después de mirar (F05.08.TUSZ): el clip DE LA ALARMA con la nota más alta del detector.
VERSIONES_CLIP = ('neurologo', 'rejilla', 'detector', 'detector_max')
NOMBRE_VERSION = {'neurologo': 'marca del neurólogo', 'rejilla': 'clip del continuo donde empieza',
                  'detector': 'primer clip de la alarma', 'detector_max': 'clip de la alarma con más nota'}
VERSIONES_DETECTOR = ('detector', 'detector_max')
CARPETA_DESDE_DETECTOR = '07_desde_detector'
LIMITE_DETECTOR = 12              # la regla del detector oficial: la de ≤ 12 falsas alarmas al día (F04.08.TUSZ)
SIN_CLASIFICAR = 'sin clasificar'  # lo que se apunta como predicción de una crisis que el detector no ve


def carpeta_desde_detector(corpus='tusz'):
    """outputs/fase_05_clasificacion/<corpus>/07_desde_detector"""
    return carpeta_corpus(5, corpus) / CARPETA_DESDE_DETECTOR


# ---------------------------------------------------------------------------------------------------------------
# Examen final de la clasificación en 🟢 eval (F05.09.TUSZ). Fijado el 2026-12-09, ANTES de abrir 🟢 eval.
# ---------------------------------------------------------------------------------------------------------------
# Modelo: el que decida F05.08.TUSZ (mezcla_3 o mezcla_3_realista). Cada crisis de 🟢 eval la puntúan los 5 modelos de pliegue ya validados (XGBoost y red) y
# se hace la media; después, la mezcla 50/50 de siempre. No se entrena nada con 🟢 eval ni se reentrena con todo.
# Cifra principal: F1 macro (con la que se decidió todo). F1 ponderada, exactitud equilibrada y AUC por clase, aparte.
# Intervalos: sorteando pacientes, como siempre. Ojo, dicho antes de mirar: las 49 ausencias (AB) de 🟢 eval son de UN
# solo paciente (aaaaafcf, ya mirado en F04.19-F04.20.TUSZ al estudiar la detección): la cifra de AB en 🟢 eval es la
# de ese paciente y su intervalo no dice si generaliza.
CARPETA_EXAMEN_FINAL_CLASIFICACION = '09_examen_final'      # F05.09.TUSZ (era F05.08 antes de añadir los clips realistas)
CIFRA_PRINCIPAL_EXAMEN = 'F1 macro'


def carpeta_examen_final_clasificacion(corpus='tusz'):
    """outputs/fase_05_clasificacion/<corpus>/09_examen_final"""
    return carpeta_corpus(5, corpus) / CARPETA_EXAMEN_FINAL_CLASIFICACION


# ---------------------------------------------------------------------------------------------------------------
# Clips realistas (F05.08.TUSZ). ⚠️ AÑADIDO DESPUÉS DE MIRAR F05.07.TUSZ (2026-12-09). Fijado antes de entrenar.
# ---------------------------------------------------------------------------------------------------------------
# Qué se vio en F05.07: con el clip del continuo (la crisis empieza a mitad del clip y el clip no se corta al acabar)
# la F1 macro baja 0,16 con claridad; las ausencias pasan de 95 % a 55 %. El clasificador aprendió con clips
# "perfectos" (empiezan justo en el inicio marcado y llevan relleno tras el final), que en la demo no existen.
# Arreglo: enseñarle clips como los de la demo. De cada crisis se leen del EDF 4 clips de 12 s ENTEROS (sin relleno),
# con el inicio de la crisis a 0, 3, 6 y 9 s del principio del clip, con la cadena de siempre (F02.02 + F02.05).
# Misma receta de modelos (XGBoost + red preentrenada, mezcla 50/50), mismos pliegues y semillas; cada clip de una crisis
# pesa 1/4 (cada crisis sigue pesando lo mismo).
POSICIONES_INICIO_S = (0, 3, 6, 9)
CALENTAR_DESPLAZADOS_S = 10        # segundos que se leen antes del clip para que el filtro arranque "caliente"
CARPETA_CLIPS_REALISTAS = '08_clips_realistas'
NOMBRE_XGB_REALISTA = 'x3_xgboost_realista'
NOMBRE_RED_REALISTA = 'r3_red_realista'
NOMBRE_MEZCLA_REALISTA = 'mezcla_3_realista'
# Regla para quedarse con el modelo realista (fijada ANTES de entrenarlo): por parejas, sorteando pacientes,
#   - gana al actual (mezcla_3) en F1 macro con los clips desplazados (los de la demo): intervalo entero por encima de 0.
# Con el clip del neurólogo solo se informa (allí el actual juega con ventaja). Si no gana, se queda mezcla_3.
CIFRA_REALISTA = 'F1 macro'
# Clip desde el detector, versión 'detector_max' (⚠️ también añadida después de mirar F05.07): en vez del PRIMER clip de la
# alarma (en 13 de 20 ausencias no tenía ni un segundo de la ausencia), el clip DE LA ALARMA con la nota más alta del
# detector. No usa ninguna marca del neurólogo. Se elige para la demo la versión del detector (primer clip o nota más alta)
# con más F1 macro en 🟡 dev con el modelo elegido; si empatan por parejas, la más sencilla (el primer clip).
VERSION_DETECTOR_SENCILLA = 'detector'


def carpeta_clips_realistas(corpus='tusz'):
    """outputs/fase_05_clasificacion/<corpus>/08_clips_realistas"""
    return carpeta_corpus(5, corpus) / CARPETA_CLIPS_REALISTAS
