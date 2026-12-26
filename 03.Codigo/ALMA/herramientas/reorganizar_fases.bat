@echo off
setlocal

rem ============================================================
rem  Reorganizar las fases del TFM (doble clic)
rem   fase_03/tusz -> fase_04_deteccion, fase_04 -> fase_05_clasificacion...
rem   notebooks, imagenes, salidas (outputs) y referencias en el codigo
rem
rem   1) Simulacion: guarda lo que haria en
rem      herramientas\simulacion_reorganizar_fases.txt y lo abre
rem   2) Pregunta si se aplica
rem
rem  Antes de aplicar: cerrar Jupyter, VS Code, PyCharm y las
rem  ventanas del explorador en ALMA, y hacer commit en Git.
rem  Para volver atras:  .venv\Scripts\python herramientas\reorganizar_fases.py --deshacer
rem ============================================================

cd /d "%~dp0.."
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" (
    echo [ERROR] No encuentro %cd%\%PY%
    goto :fin
)
set "PYTHONIOENCODING=utf-8"

echo Simulando...
"%PY%" herramientas\reorganizar_fases.py > herramientas\simulacion_reorganizar_fases.txt 2>&1
if errorlevel 1 (
    echo [ERROR] La simulacion encontro problemas. Mira herramientas\simulacion_reorganizar_fases.txt
    start "" notepad herramientas\simulacion_reorganizar_fases.txt
    goto :fin
)
echo Simulacion guardada en herramientas\simulacion_reorganizar_fases.txt
start "" notepad herramientas\simulacion_reorganizar_fases.txt
echo.

set /p RESP=Revisa el bloc de notas. Cerraste Jupyter, VS Code y PyCharm? Aplicar los cambios? (S/N):
if /i not "%RESP%"=="S" (
    echo No se ha cambiado nada.
    goto :fin
)

"%PY%" herramientas\reorganizar_fases.py --aplicar > herramientas\aplicado_reorganizar_fases.txt 2>&1
if errorlevel 1 (
    echo [ERROR] Fallo al aplicar. Mira herramientas\aplicado_reorganizar_fases.txt
    start "" notepad herramientas\aplicado_reorganizar_fases.txt
    goto :fin
)
echo Cambios aplicados. Registro en herramientas\aplicado_reorganizar_fases.txt
start "" notepad herramientas\aplicado_reorganizar_fases.txt

:fin
echo.
pause
