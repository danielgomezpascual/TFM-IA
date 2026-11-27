@echo off
setlocal

rem ============================================================
rem  F01.03 de TUSZ con _tusz al final del nombre (doble clic)
rem   03v_visualizacion_crisis.ipynb -> 03v_visualizacion_crisis_tusz.ipynb
rem   (+ el lanzador, sus copias ejecutadas y la galeria)
rem
rem   1) Simulacion: guarda lo que cambiaria en
rem      herramientas\simulacion_renombrar_notebooks_03_tusz.txt y lo abre
rem   2) Pregunta si se aplica
rem
rem  Antes de aplicar: cerrar Jupyter, VS Code y PyCharm,
rem  y hacer commit en Git para poder deshacer.
rem ============================================================

cd /d "%~dp0.."
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" (
    echo [ERROR] No encuentro %cd%\%PY%
    goto :fin
)
set "PYTHONIOENCODING=utf-8"

echo Simulando...
"%PY%" herramientas\renombrar_notebooks_03_tusz.py > herramientas\simulacion_renombrar_notebooks_03_tusz.txt 2>&1
if errorlevel 1 (
    echo [ERROR] Fallo la simulacion. Mira herramientas\simulacion_renombrar_notebooks_03_tusz.txt
    start "" notepad herramientas\simulacion_renombrar_notebooks_03_tusz.txt
    goto :fin
)
echo Simulacion guardada en herramientas\simulacion_renombrar_notebooks_03_tusz.txt
start "" notepad herramientas\simulacion_renombrar_notebooks_03_tusz.txt
echo.

set /p RESP=Revisa el bloc de notas. Cerraste Jupyter, VS Code y PyCharm? Aplicar los cambios? (S/N):
if /i not "%RESP%"=="S" (
    echo No se ha cambiado nada.
    goto :fin
)

"%PY%" herramientas\renombrar_notebooks_03_tusz.py --aplicar > herramientas\aplicado_renombrar_notebooks_03_tusz.txt 2>&1
if errorlevel 1 (
    echo [ERROR] Fallo al aplicar. Mira herramientas\aplicado_renombrar_notebooks_03_tusz.txt
    goto :fin
)
echo Cambios aplicados. Registro en herramientas\aplicado_renombrar_notebooks_03_tusz.txt

:fin
echo.
pause
