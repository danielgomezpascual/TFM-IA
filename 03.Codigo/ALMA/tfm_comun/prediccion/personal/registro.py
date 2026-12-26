"""
El fichero de pacientes: quién tiene modelo personal, entrenar uno nuevo y volver a entrenarlo cuando hay más crisis.

Motivo para cambiar: que cambie cómo se guardan o se buscan los modelos de los pacientes.

    <carpeta>/<paciente>/v01/   el primer modelo
    <carpeta>/<paciente>/v02/   el siguiente, con más crisis. El anterior no se borra: siempre se puede volver a él

    registrar(...)           de los EDF al modelo guardado, todo seguido ("entrenar paciente")
    entrenar_y_guardar(...)  lo mismo, con los minutos ya preparados. Si no hay nada nuevo que estudiar, no entrena
    buscar(...)              el último modelo de un paciente, o None si no tiene
"""

from pathlib import Path

from tfm_comun.prediccion.personal.predictor import Predictor, huella_estudio
from tfm_comun.prediccion.personal.preparar import preparar_paciente


def versiones(carpeta, paciente):
    """Las carpetas de los modelos de un paciente que están completos, del más antiguo al más nuevo."""
    return sorted((f.parent for f in (Path(carpeta) / paciente).glob('v*/ficha.json')), key=lambda r: int(r.name[1:]))


def buscar(carpeta, paciente, dispositivo='cpu'):
    """El último modelo del paciente, o None: "sin modelo personal todavía"."""
    suyas = versiones(carpeta, paciente)
    return Predictor.leer(suyas[-1], dispositivo) if suyas else None


def entrenar_y_guardar(carpeta, paciente, filas, lfft, dispositivo, agujas_hz=()):
    """(modelo, versión, si se ha entrenado ahora). Con los mismos minutos y la misma receta, lee el que ya había."""
    suyas = versiones(carpeta, paciente)
    if suyas:
        ultimo = Predictor.leer(suyas[-1], dispositivo)
        if ultimo.ficha['huella_estudio'] == huella_estudio(filas):
            return ultimo, suyas[-1].name, False
    nombre = f'v{(int(suyas[-1].name[1:]) if suyas else 0) + 1:02d}'
    Predictor.entrenar(paciente, filas, lfft, dispositivo, agujas_hz).guardar(Path(carpeta) / paciente / nombre)
    return Predictor.leer(Path(carpeta) / paciente / nombre, dispositivo), nombre, True


def registrar(carpeta, paciente, edfs, crisis, ruta_edf_de, dispositivo, agujas_hz=(), progreso=None):
    """El botón "entrenar paciente": lee sus EDF, aprende y guarda. edfs y crisis: ver preparar.preparar_paciente()."""
    filas, lfft = preparar_paciente(paciente, edfs, crisis, ruta_edf_de, agujas_hz, progreso)
    return entrenar_y_guardar(carpeta, paciente, filas, lfft, dispositivo, agujas_hz)
