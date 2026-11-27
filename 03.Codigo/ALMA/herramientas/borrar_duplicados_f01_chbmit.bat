@echo off
REM Borra las salidas antiguas de la Fase 1 de CHB-MIT que no llevan el sufijo _chbmit
REM (son copias exactas de las que si lo llevan).
chcp 65001 >nul
set "BASE=%~dp0..\outputs\fase_01\chbmit"

for %%F in (
  "01_inventario\configuracion.json"
  "01_inventario\crisis.csv"
  "01_inventario\edfs.csv"
  "01_inventario\incidencias.csv"
  "01_inventario\pacientes.csv"
  "01_inventario\figuras\linea_tiempo_pacientes.png"
  "02_eda\configuracion.json"
  "02_eda\crisis_lideres.csv"
  "02_eda\interictal_tramos.csv"
  "02_eda\pacientes_prediccion.csv"
  "02_eda\figuras\lideres_por_umbral.png"
  "02_eda\figuras\linea_tiempo_crisis_utiles.png"
  "02_eda\figuras\tiempo_entre_crisis.png"
) do (
  if exist "%BASE%\%%~F" (
    del "%BASE%\%%~F"
    echo Borrado: %%~F
  ) else (
    echo No existe: %%~F
  )
)
echo.
echo Hecho.
pause
