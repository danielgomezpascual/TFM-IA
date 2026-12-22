"""
Resultados por paciente de los ARTÍCULOS de referencia en CHB-MIT (F03.12.CHB), para comparar con los mismos niños.

Motivo para cambiar: que se añada un artículo o se corrija una cifra al revisarla en el PDF.

Leído el 2026-12-02 con lectura automática del texto (comprobar en el PDF antes de citar en la memoria):
- Truong et al. 2018, Neural Networks 105:104-111 (arXiv 1707.01976), tabla II. 13 pacientes. Validación: dejar
  fuera una crisis; interictal en bloques seguidos según su código (el artículo dice al azar). SOP 30 min, SPH 5 min. Global: 81,2 % y 0,16 FA/h.
- Gao et al. 2022, IEEE JTEHM 10 (PMC8936768). 16 pacientes. Dejar fuera una crisis; no evalúa crisis a < 15 min de
  la anterior. SOP 30 min, SPH 1 min. Global: 93,3 % y 0,007 FA/h. No da AUC.
Ninguno de los dos da AUC por paciente: con ellos solo se comparan crisis avisadas y falsas alarmas.
"""

import pandas as pd

TRUONG_2018 = pd.DataFrame([
    # niño, crisis, horas interictales, sensibilidad, FA/h
    ('chb01', 7, 17.0, 0.857, 0.235), ('chb02', 3, 22.9, 0.333, 0.0), ('chb03', 6, 21.9, 1.0, 0.18),
    ('chb05', 5, 13.0, 0.80, 0.19), ('chb09', 4, 12.3, 0.50, 0.12), ('chb10', 6, 11.1, 0.333, 0.0),
    ('chb13', 5, 14.0, 0.80, 0.14), ('chb14', 5, 5.0, 0.80, 0.40), ('chb18', 6, 23.0, 1.0, 0.28),
    ('chb19', 3, 24.9, 1.0, 0.0), ('chb20', 5, 20.0, 1.0, 0.25), ('chb21', 4, 20.9, 1.0, 0.23),
    ('chb23', 5, 3.0, 1.0, 0.33),
], columns=['patient', 'crisis', 'horas_inter', 'sensibilidad', 'fa_por_hora']).set_index('patient')

GAO_2022 = pd.DataFrame([
    ('chb01', 7, 1.0, 0.0), ('chb02', 3, 1.0, 0.007), ('chb03', 7, 1.0, 0.0), ('chb05', 5, 1.0, 0.0),
    ('chb07', 3, 1.0, 0.0), ('chb09', 4, 0.75, 0.020), ('chb10', 7, 0.857, 0.0), ('chb13', 12, 0.833, 0.0),
    ('chb14', 8, 0.875, 0.083), ('chb16', 10, 0.875, 0.0), ('chb17', 3, 1.0, 0.0), ('chb18', 6, 0.75, 0.0),
    ('chb19', 3, 1.0, 0.0), ('chb20', 8, 1.0, 0.0), ('chb21', 4, 1.0, 0.0), ('chb23', 7, 1.0, 0.0),
], columns=['patient', 'crisis', 'sensibilidad', 'fa_por_hora']).set_index('patient')

ARTICULOS = {
    'Truong 2018': {'tabla': TRUONG_2018, 'global': (0.812, 0.16),
                    'como': 'dejar fuera una crisis; interictal en bloques seguidos; 13 pacientes elegidos'},
    'Gao 2022': {'tabla': GAO_2022, 'global': (0.933, 0.007),
                 'como': 'dejar fuera una crisis; no evalúa crisis a < 15 min de la anterior; 16 pacientes'},
}


def global_ninos(d):
    """Cifras globales de una tabla por niño con crisis, avisadas, falsas_alarmas y horas_inter (las nuestras)."""
    return {'niños': len(d), 'niños 🟢': int(d.veredicto.str.startswith('🟢').sum()) if 'veredicto' in d else None,
            'crisis': int(d.crisis.sum()), 'sensibilidad': d.avisadas.sum() / d.crisis.sum(),
            'FA/h': d.falsas_alarmas.sum() / d.horas_inter.sum(), 'AUC mediana': d.auc.median() if 'auc' in d else None,
            'horas de calma': d.horas_inter.sum()}
