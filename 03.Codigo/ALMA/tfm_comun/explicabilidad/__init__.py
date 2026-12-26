"""Explicabilidad (Fase 6): en qué se fija cada modelo ya entrenado. Aquí no se entrena ni se retoca nada.

    parametros.py        -> los números de la fase, fijados antes de mirar.
    casos.py             -> qué momentos se explican, con una regla fija (F06.01.TUSZ).
    tapar.py             -> tapar trozos del EEG con calma del mismo paciente y ver cuánto baja la nota. Vale para cualquier modelo.
    detector_tapado.py   -> cómo contesta el detector (F04.25.TUSZ) a un trozo de EEG tapado.
    shap_xgboost.py      -> cuánto empuja cada medida en XGBoost.
    comparar.py          -> el mapa del modelo frente a los canales que marcó TUSZ.
    figuras_deteccion.py -> las figuras de F06.01.TUSZ.
    propagacion.py       -> lo que hace la crisis en la cabeza, sin ningún modelo: cómo se extiende y qué ritmos suben.
    ficha.py             -> la ficha de una crisis: todas sus figuras seguidas. La misma servirá para explicar un EEG (F06.04).
    casos_tipo.py        -> qué crisis se explican en la clasificación, con una regla fija (F06.02.TUSZ).
    clasificador_tapado.py -> cómo contesta el clasificador (F05.33.TUSZ) a una crisis con trozos tapados.
    shap_clasificador.py -> SHAP en los dos XGBoost del clasificador.
    figuras_tipo.py      -> las figuras propias de F06.02.TUSZ.
    predictor_tapado.py  -> cómo contesta la GRU de un niño (F03.27.CHB) a un minuto con trozos tapados (F06.03.CHB).
    shap_ritmos.py       -> SHAP por ritmos, para una red que lee la log-FFT.
    crisis_chbmit.py     -> una crisis de CHB-MIT, con su señal pasada a electrodos, para las mismas figuras.
    figuras_aviso.py     -> las figuras propias de F06.03.CHB.
    firma_ausencia.py    -> por qué saltó la firma de punta-onda en una ausencia.
    figuras_crisis.py    -> las figuras de la crisis en la cabeza y del cerebro 3D. Valen para toda la fase.
"""
