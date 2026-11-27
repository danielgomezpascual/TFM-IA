@echo off
setlocal

rem ============================================================
rem  Funciones del F01.03v de TUSZ -> tfm_comun (para usarlas tambien en CHB-MIT)
rem
rem   1) Cambia fase_01\tusz\03v_visualizacion_crisis.ipynb: quita las funciones
rem      que definia dentro y las importa de tfm_comun (senal\firma_crisis.py y
rem      visual\trazado_eeg.py). Guarda antes una copia:
rem      fase_01\tusz\03v_visualizacion_crisis.antes_de_extraer.ipynb
rem      (registro: herramientas\aplicado_extraer_03v.txt)
rem   2) Comprueba que todos los imports funcionan
rem      (resultado: herramientas\comprobacion_extraer_03v.txt, se abre al final)
rem
rem  Antes: commit en Git y cerrar Jupyter, VS Code y PyCharm.
rem ============================================================

cd /d "%~dp0.."
set "PY=.venv\Scripts\python.exe"
set "PYTHONIOENCODING=utf-8"
echo Carpeta ALMA: %cd%
echo.

if not exist "%PY%" goto :sin_python
if not exist "tfm_comun\senal\firma_crisis.py" goto :sin_modulos
if not exist "tfm_comun\dataset\chbmit\tramo.py" goto :sin_modulos

rem 1) Notebook de TUSZ
echo 1) Cambiando el F01.03v de TUSZ...
"%PY%" herramientas\extraer_funciones_03v.py --aplicar > herramientas\aplicado_extraer_03v.txt 2>&1
if errorlevel 1 goto :error_extraer
echo    OK (detalle en herramientas\aplicado_extraer_03v.txt)

rem 2) Comprobacion
echo 2) Comprobando los imports...
"%PY%" herramientas\comprobar_imports.py > herramientas\comprobacion_extraer_03v.txt 2>&1
if errorlevel 1 goto :error_comprobacion
echo    OK: todos los imports funcionan.
echo.
echo Terminado. Ejecuta F01.03v.TUSZ para ver que sale lo mismo que antes.
start "" notepad herramientas\comprobacion_extraer_03v.txt
goto :fin

:sin_python
echo [ERROR] No encuentro %cd%\%PY%
goto :fin
:sin_modulos
echo [ERROR] Faltan tfm_comun\senal\firma_crisis.py o tfm_comun\dataset\chbmit\tramo.py. No toco nada.
goto :fin
:error_extraer
echo [ERROR] No se pudo cambiar el notebook. Mira herramientas\aplicado_extraer_03v.txt
start "" notepad herramientas\aplicado_extraer_03v.txt
goto :fin
:error_comprobacion
echo [AVISO] La comprobacion encontro problemas. Se abre herramientas\comprobacion_extraer_03v.txt
start "" notepad herramientas\comprobacion_extraer_03v.txt
goto :fin

:fin
echo.
pause
