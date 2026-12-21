@echo off
setlocal EnableExtensions
title Compilar 8 clasificadores portables

set "ROOT=%~dp0"
set "PY=%ROOT%ENTORNO_INDIRA\Scripts\python.exe"
set "ICON=%ROOT%logo_manos_rojo_windows.ico"
set "MODELS=%ROOT%indra_models"
set /a FAILED=0

if not exist "%PY%" (
  echo ERROR: No se encuentra el Python del entorno ENTORNO_INDIRA.
  pause
  exit /b 1
)
if not exist "%ICON%" (
  echo ERROR: No se encuentra logo_manos_rojo_windows.ico en esta carpeta.
  pause
  exit /b 1
)
if not exist "%MODELS%\." (
  echo ERROR: No se encuentra la carpeta indra_models.
  pause
  exit /b 1
)
if not exist "%ROOT%dist" mkdir "%ROOT%dist"
if not exist "%ROOT%build" mkdir "%ROOT%build"

for %%F in (
  Clasificador_RECIBO_REPORTES_CONCLUSION_1_1_8
  Clasificador_OFICIOS_1_1_8
  Clasificador_EXPEDIENTE_TECNICO_1_1_3
  Clasificador_COMPROBANTES_DOMICILIO_1_1_3
  Clasificador_CARTA_COMPROMISO_1_1_6
  Clasificador_ACTAS_NACIMIENTO_1_2_1
  Clasificador_ACTA_ASAMBLEA_1_1_3
  Clasificador_SOLICITUD_1_1_5
) do call :COMPILAR %%F

echo.
if %FAILED% EQU 0 (
  echo COMPILACION TERMINADA: los 8 EXE se generaron correctamente.
  if exist "%ROOT%build" rmdir /s /q "%ROOT%build"
) else (
  echo ATENCION: %FAILED% compilacion(es) fallaron. Se conserva BUILD para diagnostico.
)
echo Ejecutables: "%ROOT%dist"
pause
exit /b %FAILED%

:COMPILAR
set "NAME=%~1"
echo.
echo ============================================================
echo Compilando %NAME%
echo ============================================================
if not exist "%ROOT%%NAME%.py" (
  echo ERROR: No existe "%ROOT%%NAME%.py"
  set /a FAILED+=1
  exit /b 0
)
"%PY%" -m PyInstaller --noconfirm --clean --onefile --windowed --noupx --name "%NAME%" --icon "%ICON%" --add-data "%MODELS%;indra_models" --collect-all indra_ocr --collect-all onnxruntime --collect-all cv2 --collect-all numpy --collect-all pymupdf --collect-all PIL --collect-all tkinterdnd2 --collect-all pyzbar --hidden-import onnxruntime.capi.onnxruntime_pybind11_state --hidden-import pyzbar.pyzbar --distpath "%ROOT%dist" --workpath "%ROOT%build\%NAME%" --specpath "%ROOT%build\specs" "%ROOT%%NAME%.py"
if errorlevel 1 (
  echo ERROR al compilar %NAME%
  set /a FAILED+=1
) else (
  echo OK: %NAME%.exe
)
exit /b 0
