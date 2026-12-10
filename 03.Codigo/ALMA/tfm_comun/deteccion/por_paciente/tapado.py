"""
Tapar canales al azar al afinar (aumento de datos): ClipsEnMemoria que, SOLO al entrenar, apaga algunos canales.

Motivo para cambiar: que cambie qué se tapa al afinar el detector de un paciente.

En sencillo: en la vida real un electrodo se despega a veces. Si al aprender se "apaga" de vez en cuando un canal
(se pone a 0 = "lo normal"), el detector no puede depender de un único electrodo favorito. Usa la función de siempre
(red/aumentos/enmascarado.apagar_canales). Al poner nota (examen) no se tapa nada.
"""

from tfm_comun.red.aumentos.enmascarado import apagar_canales
from tfm_comun.red.clips.en_memoria import ClipsEnMemoria


class ClipsConTapado(ClipsEnMemoria):
    """Igual que ClipsEnMemoria, pero al servir lotes PARA ENTRENAR (con generador) tapa canales al azar.

    Parámetros extra:
        probabilidad_canal: de cada canal de cada clip, la probabilidad de apagarlo (0 = no tapa nada).
    """

    def __init__(self, *args, probabilidad_canal=0.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.probabilidad_canal = float(probabilidad_canal)

    def lote(self, posiciones, reflejo=0.0, generador=None):
        x, mascara, y, w = super().lote(posiciones, reflejo=reflejo, generador=generador)
        if generador is not None and self.probabilidad_canal > 0:        # solo al entrenar (puntuar no da generador)
            x = apagar_canales(x, self.probabilidad_canal, generador)
        return x, mascara, y, w
