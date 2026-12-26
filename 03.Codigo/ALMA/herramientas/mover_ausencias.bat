@echo off
setlocal
rem Mueve los notebooks de la rama de ausencias (F04.14 - F04.20) a su carpeta.
rem Solo mueve notebooks: los resultados (outputs) y los codigos no cambian.
rem Para volver atras: mover_ausencias.bat --deshacer

set "FASE=%~dp0..\fase_04_deteccion"
set "ORIGEN=%FASE%\tusz"
set "DESTINO=%FASE%\tusz_ausencias"
if /I "%~1"=="--deshacer" (
    set "ORIGEN=%FASE%\tusz_ausencias"
    set "DESTINO=%FASE%\tusz"
)

if not exist "%ORIGEN%\" (
    echo [ERROR] No existe la carpeta "%ORIGEN%"
    pause
    exit /b 1
)
if not exist "%DESTINO%\" mkdir "%DESTINO%"

set /a FALLOS=0
for %%N in (
    14_ausencias_datos_tusz
    15_ausencias_linea_base_tusz
    16_ausencias_continuo_tusz
    17_ausencias_red_tusz
    18_ausencias_dev_completo_tusz
    19_ausencias_examen_final_tusz
    20_ausencias_dificiles_tusz
) do call :mover %%N

echo.
if %FALLOS%==0 (echo Terminado: todo en su sitio.) else (echo Terminado con %FALLOS% avisos: revisa las lineas de arriba.)
pause
exit /b %FALLOS%

:mover
if exist "%DESTINO%\%1.ipynb" (
    if exist "%ORIGEN%\%1.ipynb" (
        echo [AVISO] %1.ipynb esta en las dos carpetas: no se toca
        set /a FALLOS+=1
    ) else (
        echo [YA ESTABA] %1.ipynb
    )
    exit /b 0
)
if not exist "%ORIGEN%\%1.ipynb" (
    echo [AVISO] No encuentro %1.ipynb
    set /a FALLOS+=1
    exit /b 0
)
move "%ORIGEN%\%1.ipynb" "%DESTINO%\" >nul
if errorlevel 1 (
    echo [AVISO] No se pudo mover %1.ipynb: cierralo y repite
    set /a FALLOS+=1
) else (
    echo [MOVIDO] %1.ipynb
)
exit /b 0
