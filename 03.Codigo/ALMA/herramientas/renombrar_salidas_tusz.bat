@echo off
setlocal

rem ============================================================
rem  Salidas de TUSZ con _tusz al final del nombre (doble clic)
rem   crisis.csv -> crisis_tusz.csv, en el disco y en el codigo
rem
rem   1) Simulacion: guarda lo que cambiaria en
rem      herramientas\simulacion_renombrar_tusz.txt y lo abre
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
"%PY%" herramientas\renombrar_salidas_tusz.py > herramientas\simulacion_renombrar_tusz.txt 2>&1
if errorlevel 1 (
    echo [ERROR] Fallo la simulacion. Mira herramientas\simulacion_renombrar_tusz.txt
    start "" notepad herramientas\simulacion_renombrar_tusz.txt
    goto :fin
)
echo Simulacion guardada en herramientas\simulacion_renombrar_tusz.txt
start "" notepad herramientas\simulacion_renombrar_tusz.txt
echo.

set /p RESP=Revisa el bloc de notas. Cerraste Jupyter, VS Code y PyCharm? Aplicar los cambios? (S/N):
if /i not "%RESP%"=="S" (
    echo No se ha cambiado nada.
    goto :fin
)

"%PY%" herramientas\renombrar_salidas_tusz.py --aplicar > herramientas\aplicado_renombrar_tusz.txt 2>&1
if errorlevel 1 (
    echo [ERROR] Fallo al aplicar. Mira herramientas\aplicado_renombrar_tusz.txt
    goto :fin
)
echo Cambios aplicados. Registro en herramientas\aplicado_renombrar_tusz.txt

:fin
echo.
pause
