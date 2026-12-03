@echo off
setlocal EnableExtensions
set "SRC=%~dp0"
if "%SRC:~-1%"=="\" set "SRC=%SRC:~0,-1%"
set "OUT=%SRC%\qwnrun.exe"
python "%SRC%\tools\build_native.py"
if %ERRORLEVEL% EQU 0 (
  echo Built: %OUT%
  endlocal
  exit /b 0
)
echo [ERROR] Native build failed; inspect clang and MSVC Build Tools installation. 1>&2
endlocal
exit /b 1
