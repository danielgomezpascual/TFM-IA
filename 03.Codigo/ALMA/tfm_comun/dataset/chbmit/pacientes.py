"""
Pacientes de 🧒 CHB-MIT: sexo y edad (fichero SUBJECT-INFO).

Motivo para cambiar: que cambie de dónde salen los datos de los pacientes.

Dos casos especiales que dice la documentación de CHB-MIT:
    - chb21 es la MISMA niña que chb01, grabada 1,5 años después. Si se cuentan personas, son 22, no 23.
    - chb24 se añadió más tarde y no está en SUBJECT-INFO (sexo y edad desconocidos).
"""

import pandas as pd

from tfm_comun.entorno.rutas import RUTA_CHBMIT

MISMA_PERSONA = {'chb21': 'chb01'}
NOTAS = {
    'chb01': 'misma niña que chb21',
    'chb21': 'misma niña que chb01, 1,5 años después',
    'chb24': 'añadido más tarde: sin sexo ni edad en SUBJECT-INFO',
}


def leer_pacientes():
    """Tabla con una fila por paciente: patient, sexo ('F'/'M'), edad_anios, persona (chb21 -> chb01) y nota."""
    ruta = RUTA_CHBMIT / 'SUBJECT-INFO'
    assert ruta.exists(), f'No encuentro {ruta}.'
    filas = []
    for linea in ruta.read_text(encoding='utf-8').splitlines()[1:]:
        partes = linea.split()
        if len(partes) == 3:
            filas.append({'patient': partes[0], 'sexo': partes[1], 'edad_anios': float(partes[2])})
    pacientes = pd.DataFrame(filas)
    if 'chb24' not in set(pacientes.patient):
        pacientes = pd.concat([pacientes, pd.DataFrame([{'patient': 'chb24', 'sexo': None, 'edad_anios': None}])],
                              ignore_index=True)
    pacientes['persona'] = pacientes.patient.map(lambda p: MISMA_PERSONA.get(p, p))
    pacientes['nota'] = pacientes.patient.map(NOTAS).fillna('')
    return pacientes.sort_values('patient').reset_index(drop=True)
