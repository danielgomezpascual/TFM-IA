@echo off
setlocal

rem ============================================================
rem  Paso D (automatico): lo propio de TUSZ a tfm_comun\dataset\tusz\
rem
rem   1) Copia los modulos nuevos (herramientas\paso_D\tfm_comun -> tfm_comun)
rem   2) Borra los modulos viejos de tfm_comun\dataset (edf, anotaciones,
rem      particiones, catalogo), que ahora estan en dataset\tusz\
rem   3) Actualiza imports y nombres en notebooks y .py
rem      (registro: herramientas\aplicado_paso_D.txt)
rem   4) Comprueba que todos los imports funcionan
rem      (resultado: herramientas\comprobacion_paso_D.txt, se abre al final)
rem
rem  Antes: commit en Git y cerrar Jupyter, VS Code y PyCharm.
rem ============================================================

cd /d "%~dp0.."
set "PY=.venv\Scripts\python.exe"
set "PYTHONIOENCODING=utf-8"
set "LOG=herramientas\reorganizar_paso_D.log"
echo Inicio %date% %time% > "%LOG%"
echo Carpeta ALMA: %cd%
echo.

if not exist "%PY%" goto :sin_python
if not exist "herramientas\paso_D\tfm_comun\dataset\tusz\" goto :sin_paso_d
if exist "tfm_comun\dataset\tusz\edf.py" goto :ya_hecho

rem 1) Modulos nuevos
echo 1) Copiando los modulos nuevos...
xcopy "herramientas\paso_D\tfm_comun" "tfm_comun" /E /I /Y /Q >> "%LOG%" 2>&1
if not exist "tfm_comun\dataset\tusz\edf.py" goto :error_copia
echo    OK

rem 2) Modulos viejos
echo 2) Borrando los modulos viejos de tfm_comun\dataset...
for %%F in (edf anotaciones particiones catalogo) do if exist "tfm_comun\dataset\%%F.py" del /q "tfm_comun\dataset\%%F.py" >> "%LOG%" 2>&1
if exist "tfm_comun\dataset\__pycache__\" rmdir /s /q "tfm_comun\dataset\__pycache__" >> "%LOG%" 2>&1
echo    OK

rem 3) Imports y nombres
echo 3) Actualizando imports y nombres...
"%PY%" herramientas\actualizar_referencias.py --paso D --aplicar > herramientas\aplicado_paso_D.txt 2>&1
if errorlevel 1 goto :error_actualizar
echo    OK (detalle en herramientas\aplicado_paso_D.txt)

rem 4) Comprobacion
echo 4) Comprobando los imports...
"%PY%" herramientas\comprobar_imports.py > herramientas\comprobacion_paso_D.txt 2>&1
if errorlevel 1 goto :error_comprobacion
echo    OK: todos los imports funcionan.
echo.
echo Paso D terminado.
echo Fin OK >> "%LOG%"
start "" notepad herramientas\comprobacion_paso_D.txt
goto :fin

:sin_python
echo [ERROR] No encuentro %cd%\%PY%
goto :fin
:sin_paso_d
echo [ERROR] No encuentro herramientas\paso_D\tfm_comun. No toco nada.
goto :fin
:ya_hecho
echo [ERROR] tfm_comun\dataset\tusz ya existe: parece que el paso D ya se hizo. No toco nada.
goto :fin
:error_copia
echo [ERROR] No se copiaron los modulos nuevos. Mira %LOG%
goto :fin
:error_actualizar
echo [ERROR] Fallo al actualizar los imports. Mira herramientas\aplicado_paso_D.txt
start "" notepad herramientas\aplicado_paso_D.txt
goto :fin
:error_comprobacion
echo [AVISO] La comprobacion encontro problemas. Se abre herramientas\comprobacion_paso_D.txt
start "" notepad herramientas\comprobacion_paso_D.txt
goto :fin

:fin
echo.
pause
