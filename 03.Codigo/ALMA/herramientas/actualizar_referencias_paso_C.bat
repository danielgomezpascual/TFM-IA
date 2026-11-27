@echo off
setlocal

rem ============================================================
rem  Paso C: actualizar referencias del codigo (doble clic)
rem   1) Simulacion: guarda lo que cambiaria en
rem      herramientas\simulacion_paso_C.txt y lo abre
rem   2) Pregunta si se aplica
rem ============================================================

cd /d "%~dp0.."
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" (
    echo [ERROR] No encuentro %cd%\%PY%
    goto :fin
)
set "PYTHONIOENCODING=utf-8"

echo Simulando...
"%PY%" herramientas\actualizar_referencias.py --paso C > herramientas\simulacion_paso_C.txt 2>&1
if errorlevel 1 (
    echo [ERROR] Fallo la simulacion. Mira herramientas\simulacion_paso_C.txt
    start "" notepad herramientas\simulacion_paso_C.txt
    goto :fin
)
echo Simulacion guardada en herramientas\simulacion_paso_C.txt
start "" notepad herramientas\simulacion_paso_C.txt
echo.

set /p RESP=Revisa el bloc de notas. Aplicar los cambios? (S/N):
if /i not "%RESP%"=="S" (
    echo No se ha cambiado nada.
    goto :fin
)

"%PY%" herramientas\actualizar_referencias.py --paso C --aplicar > herramientas\aplicado_paso_C.txt 2>&1
if errorlevel 1 (
    echo [ERROR] Fallo al aplicar. Mira herramientas\aplicado_paso_C.txt
    goto :fin
)
echo Cambios aplicados. Registro en herramientas\aplicado_paso_C.txt

:fin
echo.
pause
