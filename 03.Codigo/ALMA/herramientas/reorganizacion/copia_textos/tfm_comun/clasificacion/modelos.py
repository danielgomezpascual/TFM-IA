"""Los modelos de la línea base de clasificación (F04.02.TUSZ).

Motivo para cambiar: que cambie cómo se crea o se entrena un modelo de la línea base.

Tres modelos, de menos a más:
    siempre_CF       no aprende nada: dice siempre la clase más grande. Es el suelo.
    atajo_duracion   XGBoost que solo ve cuántos segundos reales tiene el clip. Si acierta mucho las ausencias,
                     es por lo cortas que son, no por su forma: es el "techo del atajo" (como en F02.04).
    xgboost_medidas  XGBoost con las 160 medidas de la onda: el de verdad.
"""

import numpy as np
from xgboost import XGBClassifier

from tfm_comun.clasificacion.parametros import CLASES_TANG, SEMILLA_CLASIFICACION


class SiempreLaMayor:
    """Dice siempre la clase con más peso en el entrenamiento (probabilidad 1 para ella)."""

    def fit(self, x, y, sample_weight=None):
        cuentas = np.bincount(y, minlength=len(CLASES_TANG))   # sin pesos: la más frecuente de verdad
        self.clase_ = int(np.argmax(cuentas))
        self.n_clases_ = int(y.max()) + 1                      # 4, o 3 si las CT van dentro de GN (F04.05)
        return self

    def predict_proba(self, x):
        p = np.zeros((len(x), self.n_clases_), dtype=np.float32)
        p[:, self.clase_] = 1
        return p


def crear(nombre, ajustes, semilla=SEMILLA_CLASIFICACION):
    """Un modelo sin entrenar. nombre: 'siempre_CF', 'atajo_duracion' o 'xgboost_medidas'."""
    if nombre == 'siempre_CF':
        return SiempreLaMayor()
    return XGBClassifier(objective='multi:softprob', subsample=0.8, colsample_bytree=0.8, tree_method='hist',
                         eval_metric='mlogloss', random_state=semilla, n_jobs=-1, **ajustes)


def entradas(nombre, crisis, medidas):
    """Qué ve cada modelo: el atajo, solo los segundos reales del clip; los demás, las 160 medidas."""
    if nombre == 'atajo_duracion':
        return crisis[['segundos_validos']].to_numpy(np.float32)
    return np.asarray(medidas, dtype=np.float32)


def etiquetas(crisis):
    """La clase como número: su posición en su familia (clases.py). Tang: CF 0, GN 1, AB 2, CT 3 (con 3 clases, CT no
    aparece). Anexo (F04.06): fnsz 0, cpsz 1, gnsz 2, absz 3, tcsz 4."""
    from tfm_comun.clasificacion.clases import familia
    return crisis.clase_tang.map({c: i for i, c in enumerate(familia(crisis.clase_tang))}).to_numpy(int)


def importancia(modelo):
    """La "ganancia" de cada medida (cuánto mejoran los árboles al usarla), repartida para que sume 1."""
    ganancia = modelo.get_booster().get_score(importance_type='gain')
    valores = np.array([ganancia.get(f'f{i}', 0.0) for i in range(modelo.n_features_in_)])
    return valores / valores.sum() if valores.sum() > 0 else valores
