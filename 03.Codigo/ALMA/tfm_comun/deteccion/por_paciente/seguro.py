"""
Regla de seguridad del detector por paciente (p7, F03.11.TUSZ): cada paciente usa su detector propio SOLO si, en sus
sesiones de examen ANTERIORES, ha separado mejor sus crisis que el detector general.

Motivo para cambiar: que cambie cómo se decide, sesión a sesión, entre el detector propio y el general.

En sencillo (como no cambiar de gafas hasta comprobar que con las nuevas ves mejor):
    - Las sesiones de examen de cada paciente van en orden. Al llegar a una sesión, se miran las sesiones de examen
      que ya pasaron: en ellas los dos detectores (general y propio) ya pusieron nota sin haberlas visto al aprender.
    - Se compara cómo separan los clips de sus crisis (⚡) de su EEG normal (💤) con la AUC: 1 = perfecto, 0,5 = azar.
      La AUC no depende del umbral de alarma, así que compara los detectores, no las reglas.
    - Si el propio supera al general en más de MARGEN_SEGURO_AUC, esa sesión usa el propio; si no (o si aún no hay
      sesiones pasadas con crisis y EEG normal para comparar), sigue con el general.
Nunca se mira la sesión que se va a examinar ni las de después: la decisión es "hacia delante", como en la app.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def _auc(nota, es_crisis):
    return float(roc_auc_score(es_crisis, nota)) if 0 < es_crisis.sum() < len(es_crisis) else np.nan


def nota_segura(clips, nota_general, nota_propia, planes, margen=0.0):
    """La nota de p7: la del detector propio en las sesiones donde se lo ha ganado, la general en el resto.

    Parámetros:
        clips: los clips del estudio en orden (con 'patient', 'session', 'examen' y 'segundos_crisis').
        nota_general, nota_propia: las notas (mezcla) de p0 y de la receta afinada, en el orden de `clips`.
        planes: las sesiones de examen de cada paciente, EN ORDEN (sesiones.planes(..., 'pasado')).
        margen: cuánto tiene que superar la AUC del propio a la del general para usarlo.
    Devuelve: (nota, decisiones): decisiones tiene una fila por sesión de examen con las sesiones pasadas que se miraron,
        las dos AUC y si usa el propio.
    """
    nota_general, nota_propia = np.asarray(nota_general, float), np.asarray(nota_propia, float)
    nota = nota_general.copy()
    paciente, sesion = clips.patient.to_numpy(), clips.session.to_numpy()
    es_crisis = (clips.segundos_crisis.to_numpy(float) > 0).astype(int)
    examen = clips.examen.to_numpy(bool)
    filas = []
    for p, plan in planes.groupby('patient', sort=False):
        pasadas = []
        for s in plan.session:
            m = (paciente == p) & np.isin(sesion, pasadas) & examen
            auc_g, auc_p = _auc(nota_general[m], es_crisis[m]), _auc(nota_propia[m], es_crisis[m])
            usa = bool(np.isfinite(auc_g) and np.isfinite(auc_p) and auc_p > auc_g + margen)
            if usa:
                actual = (paciente == p) & (sesion == s)
                nota[actual] = nota_propia[actual]
            filas.append({'patient': p, 'session': s, 'sesiones_pasadas': len(pasadas), 'pasadas': ' '.join(pasadas),
                          'auc_general': auc_g, 'auc_propio': auc_p, 'usa_propio': usa})
            pasadas.append(s)
    return nota, pd.DataFrame(filas)


def mirada_al_futuro(decisiones):
    """Cuántas decisiones miraron la propia sesión o alguna posterior (tiene que ser 0)."""
    fallos = 0
    for _, g in decisiones.groupby('patient', sort=False):
        orden = {s: k for k, s in enumerate(g.session)}
        for s, pasadas in zip(g.session, g.pasadas):
            fallos += sum(orden.get(x, -1) >= orden[s] for x in pasadas.split())
    return fallos
