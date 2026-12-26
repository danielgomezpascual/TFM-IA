"""
El examen por turnos en los pliegues, medido bien (F04.15 y F04.16.TUSZ, 2026-12-17).

Motivo para cambiar: que cambie cómo se examina una nota por turnos (elegir con 4 pliegues, examinar el 5.º).

    preparar_examen() -> los 5 pliegues listos: clips, crisis, episodios y alarmas de B.
    rejilla()         -> cada regla en cada pliegue (lo que se puede sumar), con un cuidador.
    elegir()          -> la regla de cada turno y la regla única (los 5 pliegues).
    examinar()        -> los 5 turnos juntos: cifras por episodio con aviso propio, por paciente y falsas alarmas.
"""

import numpy as np
import pandas as pd

from tfm_comun.deteccion.continuo.alarmas import horas_examinadas, medir
from tfm_comun.deteccion.continuo.dos_marcas import preparar, simular, tiempo_sonando
from tfm_comun.deteccion.continuo.medir_bien import aviso_propio, azar, episodios, equilibrada, por_paciente
from tfm_comun.deteccion.continuo.parametros import GRUPOS_EQUILIBRIO, TIPO_AUSENCIAS
from tfm_comun.deteccion.continuo.turnos import CLAVES, contar_pliegue, elegir_por_turnos, elegir_regla


def preparar_examen(clips, nota, crisis, al_b, fusion_s, salto_s):
    """clips y nota (de A) en el orden de alarmas.ordenar(); crisis y alarmas de B de los mismos ficheros."""
    nota, partes = np.asarray(nota, float), {}
    for k in sorted(int(p) for p in clips.pliegue.unique()):
        es = (clips.pliegue == k).to_numpy()
        c = clips[es].reset_index(drop=True)
        ficheros = set(c.file)
        cr = crisis[crisis.file.isin(ficheros)].sort_values(['file', 'inicio_s']).reset_index(drop=True)
        b = al_b[al_b.file.isin(ficheros)].reset_index(drop=True)
        partes[k] = {'listo': preparar(c, nota[es], cr, b, fusion_s, salto_s), 'crisis': cr, 'horas': horas_examinadas(c)}
    todas = pd.concat([p['crisis'] for p in partes.values()], ignore_index=True)
    eventos = episodios(todas)
    pliegue_de = clips.drop_duplicates('file').set_index('file').pliegue.astype(int)
    for k, p in partes.items():
        p['episodios'] = eventos[(eventos.file.map(pliegue_de) == k).to_numpy()].reset_index(drop=True)
    limites = pd.DataFrame({'desde': clips.groupby('file').clip_desde_s.min(),
                            'hasta': (clips.clip_desde_s + clips.segundos_validos).groupby(clips.file).max()})
    return {'partes': partes, 'crisis': todas, 'episodios': eventos, 'limites': limites, 'pliegue_de': pliegue_de,
            'horas': sum(p['horas'] for p in partes.values())}


def correr(parte, regla, cuidador=(1.0, 1.0, 1.0, 0.0), semilla=0):
    """Las alarmas, marcas y listones de una regla en un pliegue. cuidador: (falsas, crisis, ausencias, se confunde)."""
    return simular(parte['listo'], regla['umbral'], int(regla['seguidos']), regla['sube'], regla['baja'],
                   cuidador[:3], semilla, confunde=cuidador[3])


def rejilla(examen, reglas, cuidador=(1.0, 1.0, 1.0, 0.0), semilla=0, progreso=None):
    """Una fila por regla y pliegue: episodios con aviso propio por grupo, falsas y horas (columnas de turnos.py)."""
    filas = []
    for r in (reglas if progreso is None else progreso(reglas, desc='rejilla', leave=False)):
        for k, p in examen['partes'].items():
            cifras, _, al = medir(correr(p, r, cuidador, semilla)[0], p['crisis'], p['horas'])
            propio = pd.DataFrame({'crisis_id': p['episodios'].crisis_id, 'detectada': aviso_propio(al, p['episodios'])})
            filas.append({**{c: r[c] for c in CLAVES}, 'pliegue': k, **contar_pliegue(cifras, propio, p['episodios'], p['horas'])})
    return pd.DataFrame(filas)


def elegir(tabla, limite_falsas_24h):
    """(regla de cada turno, regla única con los 5 pliegues)."""
    return elegir_por_turnos(tabla, limite_falsas_24h), elegir_regla(tabla, sorted(tabla.pliegue.unique()), limite_falsas_24h)


def examinar(examen, turnos, cuidador=(1.0, 1.0, 1.0, 0.0), semilla=0, veces_azar=0):
    """Los 5 turnos juntos. turnos: {pliegue: regla}. Devuelve un dict con 'cifras', 'propio' (por episodio), 'alarmas' y 'marcas'."""
    partes = {k: correr(p, turnos[k], cuidador, semilla) for k, p in examen['partes'].items()}
    al = pd.concat([x[0] for x in partes.values()], ignore_index=True)
    marcas = [x[1] for x in partes.values() if len(x[1])]
    cr, ep = examen['crisis'], examen['episodios']
    cifras, por_crisis, al = medir(al, cr, examen['horas'])
    propio = aviso_propio(al, ep)
    grupos, media_grupos = equilibrada(propio, ep)
    media, con_aviso, pacientes = por_paciente(propio, ep)
    absz = (cr.tipo == TIPO_AUSENCIAS).to_numpy()
    falsas = al[al.falsa]
    salida = {
        'episodios (%)': 100 * propio.mean(), **{f'{g} (%)': 100 * grupos[g] for g in GRUPOS_EQUILIBRIO},
        'equilibrada (%)': 100 * media_grupos, 'media por paciente (%)': 100 * media, 'pacientes con aviso': con_aviso,
        'ausencias tocadas': int(por_crisis.detectada.to_numpy(bool)[absz].sum()), 'falsas / 24 h': cifras['falsas_24h'],
        'falsas del 1.er minuto (%)': 100 * float((falsas.inicio_s < 70).mean()) if len(falsas) else 0.0,
        'crisis tocadas, como antes (%)': 100 * cifras['sensibilidad'],
        'tiempo sonando (%)': 100 * tiempo_sonando(al, cr, examen['horas']),
    }
    if veces_azar:
        salida['azar (%)'] = 100 * azar(al, ep, examen['limites'], veces_azar)
    return {'cifras': salida, 'propio': propio, 'alarmas': al, 'marcas': pd.concat(marcas, ignore_index=True) if marcas else pd.DataFrame()}


def reglas_sin_marcas(umbrales, seguidos):
    return [{'umbral': u, 'seguidos': s, 'sube': 0.0, 'baja': 0.0} for u in umbrales for s in seguidos]


def reglas_con_marcas(umbrales, seguidos, suben, bajan):
    return [{'umbral': u, 'seguidos': s, 'sube': a, 'baja': b} for u in umbrales for s in seguidos for a in suben for b in bajan if b > 0]
