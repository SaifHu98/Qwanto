@echo off
setlocal EnableExtensions
cd /d "%~dp0"

echo.
echo   Qwanto Web Dashboard (UI Only - Loopback Static Preview)
echo.

if not exist "web\dist\index.html" (
    echo [INFO] Building web UI...
    pushd web
    call npm install
    call npm run build
    popd
    echo.
)

if not exist "web\dist\index.html" (
    echo [ERROR] Build failed - web\dist\index.html not found
    exit /b 1
)

echo [INFO] Starting web UI server on http://127.0.0.1:8080/
echo [INFO] Start a local gateway on port 8000 for live inference.
echo [INFO] Press Ctrl+C to stop.
echo.

cd web\dist
python -m http.server 8080 --bind 127.0.0.1
