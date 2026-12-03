@echo off
setlocal EnableExtensions
set "ROOT=%~dp0"
set "MODEL_PATH=%~1"
if "%MODEL_PATH%"=="" set "MODEL_PATH=%QWANTO_MODEL%"

echo.
echo   Qwanto Native - Local Inference Runtime ^& OpenAI Gateway
echo   Loopback: http://127.0.0.1:8000/
echo.

if "%MODEL_PATH%"=="" (
  echo [ERROR] Provide a verified .qwn model path: run_server.bat path\to\model.qwn
  echo         Or set QWANTO_MODEL=path\to\model.qwn
  exit /b 1
)
if not exist "%MODEL_PATH%" (
  echo [ERROR] Model file not found: "%MODEL_PATH%"
  exit /b 1
)

pushd "%ROOT%"
if not exist "c\qwnrun.exe" (
  echo [INFO] Building c\qwnrun.exe...
  call c\build_native.bat
  if errorlevel 1 (
    popd
    exit /b 1
  )
)

python c\coli web --model "%MODEL_PATH%" --host 127.0.0.1 --port 8000
set "RC=%ERRORLEVEL%"
popd
exit /b %RC%
