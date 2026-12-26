"""
Cada paciente, su alarma: el listón del vigilante A aprende de DOS marcas del cuidador (F04.14.TUSZ, 2026-12-16).

Motivo para cambiar: que cambie cómo aprende el listón de cada paciente de lo que marca el cuidador.

En sencillo, como el termostato de casa: todos salen de fábrica igual, pero si pasas calor lo bajas y si pasas frío lo
subes, y en unos días cada casa tiene el suyo.
    "era falsa"              -> el listón de ESE paciente sube un poco (suena menos).
    "hubo crisis y no sonó"  -> el listón de ESE paciente baja un poco (suena más).

Se simula en el orden en que pasan las cosas: una marca solo cambia lo que viene DESPUÉS. Las crisis anotadas hacen de
"lo que vio el cuidador"; el detector nunca las ve antes de tiempo.

El vigilante B (la firma de punta-onda) no aprende: suena siempre igual. Si B avisó de una crisis, no cuenta como
"no sonó"; y si una alarma de A se junta con una de B que tocó una crisis, no cuenta como falsa (es un solo aviso).

    preparar()     -> lo que no cambia entre reglas (una vez por examen; así la rejilla va más rápida).
    simular()      -> las alarmas de los dos vigilantes con una regla y un cuidador, y todas las marcas.
    tiempo_sonando() -> qué parte del tiempo SIN crisis está sonando la alarma (para descartar que haga trampa).

Con sube = baja = 0 da exactamente las alarmas de F04.11.TUSZ (se comprueba en el notebook).
"""

import numpy as np
import pandas as pd

from tfm_comun.deteccion.continuo.marcas_parametros import SUELO_LISTON, TOPE_LISTON
from tfm_comun.deteccion.continuo.parametros import CLIP_S, TIPO_AUSENCIAS
from tfm_comun.deteccion.continuo.vigilantes import unir

COLUMNAS_MARCAS = ['patient', 'file', 'segundo_s', 'marca', 'liston']


def preparar(clips, nota, crisis, al_b, fusion_s, salto_s):
    """Lo que no cambia entre reglas: los clips por fichero y, en cada fichero, sus crisis y lo que avisó B.

    Parámetros:
        clips: alarmas.ordenar(clips) (patient, file, clip_desde_s). nota: la de A (rango 0-1), en el mismo orden.
        crisis: (file, crisis_id, tipo, inicio_s, fin_s). al_b: las alarmas de B ya con su regla y su fusión.
    """
    paciente, fichero = clips.patient.astype(str).to_numpy(), clips.file.astype(str).to_numpy()
    nota, desde = np.asarray(nota, dtype=float), clips.clip_desde_s.to_numpy(float)
    cortes = np.r_[0, np.flatnonzero(fichero[1:] != fichero[:-1]) + 1, len(fichero)]
    crisis_de = {f: g.sort_values('inicio_s') for f, g in crisis.groupby(crisis.file.astype(str))}
    b_de = {f: list(zip(g.inicio_s, g.fin_s)) for f, g in al_b.groupby(al_b.file.astype(str))}
    ficheros = []
    for a, b in zip(cortes[:-1], cortes[1:]):
        g = crisis_de.get(fichero[a])
        tramos = [] if g is None else list(zip(g.inicio_s.astype(float), g.fin_s.astype(float), g.tipo == TIPO_AUSENCIAS))
        de_b = b_de.get(fichero[a], [])
        ficheros.append({
            'file': fichero[a], 'patient': paciente[a], 'nota': nota[a:b].tolist(), 'desde': desde[a:b].tolist(),
            'crisis': tramos,
            'avisada_por_b': [any(i < fin and f > ini for i, f in de_b) for ini, fin, _ in tramos],
            'b_acierta': [(i, f) for i, f in de_b if any(i < fin and f > ini for ini, fin, _ in tramos)],
        })
    return {'ficheros': ficheros, 'al_b': al_b, 'fusion_s': float(fusion_s), 'salto_s': float(salto_s)}


def simular(datos, umbral, seguidos, sube, baja, cuidador=(1.0, 1.0, 1.0), semilla=0, suelo=SUELO_LISTON,
            tope=TOPE_LISTON, clip_s=CLIP_S, confunde=0.0):
    """Las alarmas de los dos vigilantes, con el listón de A aprendiendo de las marcas de cada paciente.

    Parámetros:
        datos: preparar(). umbral, seguidos: el listón de salida de A y los clips seguidos (parametros.seguidos_de).
        sube, baja: cuánto mueve el listón cada marca (marcas_parametros). cuidador: probabilidad de marcar
        (falsas, crisis sin aviso, ausencias sin aviso).
        confunde: si suena y hay crisis, pero el cuidador no la ve, con qué probabilidad la trata como una falsa
        (F04.15.TUSZ). 0 = nunca se equivoca así (F04.14.TUSZ); 1 = la trata como cualquier otra falsa.
    Devuelve: (alarmas, marcas, liston_final): las alarmas como vigilantes.unir(); una fila por marca, con el listón
    que deja; y una Serie con el listón con el que acaba cada paciente.
    """
    fusion, salto = datos['fusion_s'], datos['salto_s']
    p_falsa, p_crisis, p_ausencia = cuidador
    rng = np.random.default_rng(semilla)
    filas, marcas, final = [], [], {}
    paciente, u = None, umbral

    for fich in datos['ficheros']:
        if fich['patient'] != paciente:                      # paciente nuevo: empieza con el listón de salida
            paciente, u = fich['patient'], umbral
        crisis, sono = fich['crisis'], list(fich['avisada_por_b'])
        pendiente = 0                                        # la primera crisis que aún no se ha repasado
        ini = fin = None                                     # la alarma de A en curso
        racha, previo = 0, None

        def cerrar():
            """Se apaga la alarma de A: si no tocó ninguna crisis, el cuidador puede marcar 'era falsa'."""
            nonlocal u, ini, fin
            toca = vista = False
            for k, (a, b, _) in enumerate(crisis):
                if a < fin and b > ini:
                    toca = sono[k] = True
                    if confunde > 0 and rng.random() < (p_ausencia if crisis[k][2] else p_crisis):
                        vista = True
            filas.append((fich['file'], ini, fin, ini + clip_s))
            if not toca and not any(i - fin < fusion and ini - f < fusion for i, f in fich['b_acierta']):
                if sube > 0 and (p_falsa >= 1 or rng.random() < p_falsa):
                    u = max(u, min(1 - (1 - u) * (1 - sube), tope))
                    marcas.append((paciente, fich['file'], fin, 'era falsa', u))
            elif confunde > 0 and toca and not vista and sube > 0 and rng.random() < p_falsa * confunde:
                u = max(u, min(1 - (1 - u) * (1 - sube), tope))        # sonó bien, pero nadie vio la crisis
                marcas.append((paciente, fich['file'], fin, 'era falsa (y no lo era)', u))
            ini = fin = None

        def repasar(k):
            """Ya ha pasado la crisis k: si no sonó nada, el cuidador puede marcar 'hubo crisis y no sonó'."""
            nonlocal u
            p = p_ausencia if crisis[k][2] else p_crisis
            if baja > 0 and not sono[k] and (p >= 1 or rng.random() < p):
                u = min(u, max(1 - (1 - u) / (1 - baja), suelo))
                marcas.append((paciente, fich['file'], crisis[k][1], 'no sonó', u))

        for x, t in zip(fich['nota'], fich['desde']):
            if previo is not None and abs(t - previo - salto) > 1e-6:
                racha = 0                                    # hueco de tiempo: la racha se corta
            previo = t
            racha = racha + 1 if x >= u else 0
            if racha >= seguidos:
                if ini is not None and (racha > seguidos or (fusion > 0 and t - fin < fusion)):
                    fin = t + clip_s                         # sigue la misma alarma (o se junta con la anterior)
                else:
                    if ini is not None:
                        cerrar()
                    ini, fin = t, t + clip_s
            elif ini is not None and (fusion <= 0 or t + salto - fin >= fusion):
                cerrar()                                     # ya no se puede juntar con nada: terminada
            if ini is None:
                while pendiente < len(crisis) and t > crisis[pendiente][1] + fusion:
                    repasar(pendiente)
                    pendiente += 1
        if ini is not None:
            cerrar()
        for k in range(pendiente, len(crisis)):
            repasar(k)
        final[paciente] = u

    al_a = pd.DataFrame(filas, columns=['file', 'inicio_s', 'fin_s', 'aviso_s'])
    return (unir(al_a, datos['al_b'], fusion), pd.DataFrame(marcas, columns=COLUMNAS_MARCAS),
            pd.Series(final, name='liston_final'))


def tiempo_sonando(al, crisis, horas):
    """Qué parte del tiempo SIN crisis está sonando la alarma (0-1). Una alarma que no se apaga nunca "acertaría" todas
    las crisis: si esto es bajo, los aciertos son de verdad."""
    cruce = al[['file', 'inicio_s', 'fin_s']].merge(crisis[['file', 'inicio_s', 'fin_s']], on='file', suffixes=('', '_c'))
    dentro = (np.minimum(cruce.fin_s, cruce.fin_s_c) - np.maximum(cruce.inicio_s, cruce.inicio_s_c)).clip(lower=0).sum()
    sonando = (al.fin_s - al.inicio_s).sum() - dentro
    return float(sonando / (horas * 3600 - (crisis.fin_s - crisis.inicio_s).sum()))
