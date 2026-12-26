"""
Parámetros de F03.22.CHB, fijados el 2026-12-22 antes de ejecutarlo.

Motivo para cambiar: que cambien la red, cómo se entrena o cuándo se acepta.

El artículo no publica su código. Lo marcado con [A] es suyo; con [N], elegido o cambiado por nosotros (no lo dice, o no cabe en una RTX 3060:
ellos usan una A100).
"""

CARPETA = '22_cg_mambanet'

# ---- La señal ----
FS_HZ = 200                          # [A]
VENTANA_S = 10                       # [A] 10 trozos de 1 s
VENTANAS_POR_MINUTO = 6
TOPE_UV = 500                        # [A] al estudiar se tiran las ventanas que lo pasan; [N] al examinar se recortan (no se puede tirar un minuto)

# ---- La red ----
CANALES, TROZOS, DIMENSION = 16, 10, 200          # [A]
NUCLEOS_CNN = (5, 15)                # [A]
CAPAS_GCN = 2                        # [A]
NUCLEO_MAMBA = 4                     # [A]
LSTM_OCULTO, LSTM_CAPAS = 128, 2     # [A]
ABANDONO = 0.3                       # [A]
TAMANOS = {
    'pequena': {'bloques': 4, 'estado': 16, 'ahorrar_memoria': False},      # [N] la que se entrena
    'articulo': {'bloques': 12, 'estado': 64, 'ahorrar_memoria': True},     # [A] solo si la pequeña promete: tarda muchísimo más
}
TAMANO = 'pequena'

# ---- Qué minutos se leen ----
CALMA_ESTUDIO_VECES = 3              # [N] calma guardada para ajustar cada niño: 3 minutos por cada minuto ⏳ que estudia
CALMA_SIN_EXAMEN_MIN = 300           # [N] calma de los niños que no entran en el examen: solo sirve para enseñar a la red general
SEMILLA_MINUTOS = 0

# ---- La red general: aprende con OTROS niños ----
MISMA_PERSONA = {'chb21': 'chb01'}   # son la misma niña: al examinar a una, tampoco se estudia la otra
PERSONAS_VALIDACION = 3              # [N] niños apartados para saber cuándo parar (el artículo no aclara si separa niños o ventanas)
LOTE = 64                            # [A]
GENERAL = {'epocas_max': 20, 'calentar': 2, 'paciencia': 4, 'lr': 3e-4, 'weight_decay': 1e-4}     # lr y wd [A]; épocas [N] (ellos, hasta 50)
SEMILLAS = (0,)                      # [N] ellos, cinco

# ---- El ajuste a cada niño: lo que no hace el artículo ----
AJUSTE = {'epocas': 5, 'lr': 1e-4, 'weight_decay': 1e-4}      # [N] como en F03.05.CHB: pocas vueltas y pasos pequeños

# ---- Los modelos ----
MODELOS = {
    'G': 'G · GRU, el modelo oficial',
    'CG': 'CG · CG-MambaNet, solo con otros niños',
    'CGA': 'CGA · CG-MambaNet, ajustada a cada niño',
    'X': 'X · XGBoost, la referencia',
}
NUEVOS = ('CG', 'CGA')
CONTROLES = {'momento': '🕒 solo el momento de la grabación', 'reloj': '⏰ solo la hora y la última crisis'}
LISTON_GRU = 0.8                     # el oficial. A las nuevas se les busca el listón con las mismas falsas alarmas, con los demás niños

# ---- Cuándo se acepta, y cuándo se para ----
SUBIDA_AUC = 0.03                    # de media por niño frente a la GRU, con Wilcoxon niño a niño...
ALFA = 0.05                          # ...y Bonferroni (× 2 redes nuevas). Si ninguna sube eso, no se prueba la del tamaño del artículo
LEJOS_H = 4                          # la calma del artículo: a 4 h o más, para una medida parecida a la suya
AUC_ARTICULO = 0.815                 # leída con un resumen automático: comprobar en el PDF
