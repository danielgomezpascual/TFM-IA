"""
Resultados publicados de detección de crisis en 🏥 TUSZ, para compararlos con nuestro examen final (F03.13.TUSZ).

Motivo para cambiar: que se añada o se corrija un artículo (cifras, versión de TUSZ, forma de medir).

⚠️ Comparación ORIENTATIVA: cada trabajo usa otra versión de TUSZ, otro reparto (algunos examinan en dev o en un trozo
de train) y otra forma de contar (OVLP, por eventos de SzCORE, TAES, por ventanas). Por eso cada fila lleva su versión,
su partición y su forma de medir, y una nota de en qué se parece y en qué no a lo nuestro.

Cifras revisadas el 2026-12-07 en las fuentes de 'referencia' (comprobar con el PDF antes de citarlas en la memoria).
Formato de cada fila:
    trabajo, modelo, version, particion, medida ('continuo' = crisis detectadas y falsas alarmas al día; 'eventos' =
    sensibilidad y precisión por eventos; 'clips' = AUROC de ventanas), sensibilidad (0-1), falsas_24h, precision (0-1),
    auroc, comparable ('alta' / 'media' / 'baja'), nota, referencia.
"""

import numpy as np

ARTICULOS = [
    {'trabajo': 'Golmohammadi et al. 2017', 'modelo': 'CNN/LSTM', 'version': 'v1.x', 'particion': 'dev',
     'medida': 'continuo', 'sensibilidad': 0.3083, 'falsas_24h': 6.74, 'precision': np.nan, 'auroc': np.nan,
     'comparable': 'media', 'nota': 'mismo tipo de cifra (crisis detectadas y falsas alarmas al día), en dev',
     'referencia': 'arXiv 1712.09776; cifras de dev y eval según Shah (2021), tesis de Temple University'},
    {'trabajo': 'Golmohammadi et al. 2017', 'modelo': 'CNN/LSTM', 'version': 'v1.x', 'particion': 'eval',
     'medida': 'continuo', 'sensibilidad': 0.3311, 'falsas_24h': 19.89, 'precision': np.nan, 'auroc': np.nan,
     'comparable': 'alta', 'nota': 'mismo tipo de cifra y examen ciego en eval (otra versión de TUSZ)',
     'referencia': 'Shah, V. (2021). Improved Segmentation for Automated Seizure Detection Using Channel-Dependent Posteriors. Tesis, Temple University'},
    {'trabajo': 'Shah 2021 (sistema multifase)', 'modelo': 'CNN + LSTM en dos fases', 'version': 'v1.x', 'particion': 'dev',
     'medida': 'continuo', 'sensibilidad': 0.4160, 'falsas_24h': 5.63, 'precision': np.nan, 'auroc': np.nan,
     'comparable': 'media', 'nota': 'el mejor sistema del grupo que creó TUSZ, en dev',
     'referencia': 'Shah, V. (2021). Tesis, Temple University'},
    {'trabajo': 'Shah 2021 (sistema multifase)', 'modelo': 'CNN + LSTM en dos fases', 'version': 'v1.x', 'particion': 'eval',
     'medida': 'continuo', 'sensibilidad': 0.4821, 'falsas_24h': 16.54, 'precision': np.nan, 'auroc': np.nan,
     'comparable': 'alta', 'nota': 'la referencia más parecida a la nuestra: mismo tipo de cifra y examen ciego en eval',
     'referencia': 'Shah, V. (2021). Tesis, Temple University'},
    {'trabajo': 'Lee et al. 2022', 'modelo': 'CNN2D + LSTM', 'version': 'v1.5.2', 'particion': '26 pacientes de train',
     'medida': 'continuo', 'sensibilidad': 0.75, 'falsas_24h': 47.06, 'precision': np.nan, 'auroc': 0.89,
     'comparable': 'media', 'nota': 'OVLP y falsas alarmas al día, pero ventanas de 4 s y examen en un trozo de train, no en eval',
     'referencia': 'Lee, K. et al. (2022). Real-Time Seizure Detection using EEG: A Comprehensive Comparison of Recent Approaches under a Realistic Setting. CHIL (arXiv 2201.08780)'},
    {'trabajo': 'Lee et al. 2022', 'modelo': 'ResNet-short + LSTM', 'version': 'v1.5.2', 'particion': '26 pacientes de train',
     'medida': 'continuo', 'sensibilidad': 0.75, 'falsas_24h': 64.9, 'precision': np.nan, 'auroc': 0.92,
     'comparable': 'media', 'nota': 'OVLP y falsas alarmas al día, pero ventanas de 4 s y examen en un trozo de train, no en eval', 'referencia': 'Lee, K. et al. (2022). CHIL (arXiv 2201.08780)'},
    {'trabajo': 'Wu et al. 2025 (SeizureTransformer)', 'modelo': 'U-Net + transformer', 'version': 'v2.0.3', 'particion': 'eval',
     'medida': 'eventos', 'sensibilidad': 0.7110, 'falsas_24h': np.nan, 'precision': 0.6427, 'auroc': 0.876,
     'comparable': 'media', 'nota': 'el mismo eval (43 pacientes) en una versión cercana, pero cuenta por eventos (SzCORE), '
                                  'entrena también con Siena y no da falsas alarmas al día',
     'referencia': 'Wu, K., Zhao, Z., Yener, B. (2025). SeizureTransformer. arXiv 2504.00336 (ganador del reto de detección de 2025)'},
    {'trabajo': 'Tang et al. 2022', 'modelo': 'DCRNN preentrenada (12 s)', 'version': 'v1.5.2', 'particion': 'dev (como test)',
     'medida': 'clips', 'sensibilidad': np.nan, 'falsas_24h': np.nan, 'precision': np.nan, 'auroc': 0.866,
     'comparable': 'baja', 'nota': 'AUROC de clips de 12 s: su prueba es dev v1.5.2, 19 electrodos sin montaje TCP',
     'referencia': 'Tang, S. et al. (2022). Self-Supervised Graph Neural Networks for Improved EEG Seizure Analysis. ICLR'},
    {'trabajo': 'Tang et al. 2022', 'modelo': 'DCRNN sin preentrenar (12 s)', 'version': 'v1.5.2', 'particion': 'dev (como test)',
     'medida': 'clips', 'sensibilidad': np.nan, 'falsas_24h': np.nan, 'precision': np.nan, 'auroc': 0.824,
     'comparable': 'baja', 'nota': 'AUROC de clips de 12 s: su prueba es dev v1.5.2, 19 electrodos sin montaje TCP', 'referencia': 'Tang, S. et al. (2022). ICLR'},
]

# Lo que piden los clínicos para usar un detector (Shah et al., 2020, IEEE SPMB).
OBJETIVO_CLINICO = {'sensibilidad': 0.75, 'falsas_24h': 1.0,
                    'referencia': 'Shah, V. et al. (2020). Validation of Temporal Scoring Metrics for Automatic Seizure Detection. IEEE SPMB'}
