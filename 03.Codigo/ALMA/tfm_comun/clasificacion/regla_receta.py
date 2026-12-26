"""La regla para aceptar la receta nueva, fijada el 2026-12-23 ANTES de entrenar (F05.29.TUSZ).

Motivo para cambiar: que cambie cuándo se acepta la receta nueva.

La candidata cambia a la vez las redes y XGBoost: es UN paquete y UNA prueba. Se juzga crisis a crisis frente al sistema
definitivo (F05.18). Los cambios por separado se enseñan, pero no deciden.
"""

import pandas as pd

from tfm_comun.clasificacion import tipo_sesion as TS
from tfm_comun.clasificacion.focal_generalizada import media_f1
from tfm_comun.clasificacion.juzgar_mejora import ausencias_acertadas, diferencia
from tfm_comun.clasificacion.regla_mejora import MAX_AUSENCIAS_PERDIDAS


def juzgar(nueva, antes, gemela, nueva_sesion, antes_sesion):
    """(tabla de condiciones, se_acepta).

    nueva, antes: {'inicio', 'desplazados': notas} crisis a crisis. gemela: notas del inicio con la receta de ahora y el mismo
    número de redes. nueva_sesion, antes_sesion: notas del inicio al cerrar la sesión (F05.27).
    """
    def texto(v):
        return f'{v:+.3f}'.replace('.', ',')
    con = '{} [{}, {}]'
    auc = TS.diferencia_auc(nueva['inicio'], antes['inicio'])
    f1 = {e: diferencia(nueva[e], antes[e], TS.NIVEL) for e in ('inicio', 'desplazados')}
    sesion = diferencia(nueva_sesion, antes_sesion, TS.NIVEL)
    perdidas = ausencias_acertadas(antes['inicio']) - ausencias_acertadas(nueva['inicio'])
    d_auc, d_f1 = TS.auc_por_paciente(nueva['inicio']) - TS.auc_por_paciente(gemela), media_f1(nueva['inicio']) - media_f1(gemela)
    tope = texto(TS.MAX_BAJADA_F1)[1:]
    filas = [('a) la AUC por paciente sube y no es suerte', con.format(*map(texto, auc)), auc[1] > 0),
             ('b) la media F1 CF-GN sube (inicio)', con.format(*map(texto, f1['inicio'])), f1['inicio'][0] > 0),
             (f'c) la media F1 CF-GN no baja más de {tope} (desplazados)', con.format(*map(texto, f1['desplazados'])), f1['desplazados'][0] >= -TS.MAX_BAJADA_F1),
             (f'd) no pierde más de {MAX_AUSENCIAS_PERDIDAS} ausencias', f'pierde {perdidas}', perdidas <= MAX_AUSENCIAS_PERDIDAS),
             ('e) gana a la receta de ahora en las dos cifras', f'AUC {texto(d_auc)} · F1 {texto(d_f1)}', min(d_auc, d_f1) > 0),
             (f'f) al cerrar la sesión, la media F1 no baja más de {tope}', con.format(*map(texto, sesion)), sesion[0] >= -TS.MAX_BAJADA_F1)]
    tabla = pd.DataFrame(filas, columns=['condición', 'resultado', 'cumple']).set_index('condición')
    tabla['cumple'] = tabla.cumple.astype(bool)
    return tabla, bool(tabla.cumple.all())
