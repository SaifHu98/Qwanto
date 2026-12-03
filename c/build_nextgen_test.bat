@echo off
setlocal EnableExtensions
set "SRC=%~dp0"
if "%SRC:~-1%"=="\" set "SRC=%SRC:~0,-1%"
set "OUT=%SRC%\test_nextgen.exe"

where cl.exe >nul 2>&1
if %ERRORLEVEL% NEQ 0 (
  if exist "%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" (
    for /f "usebackq tokens=*" %%I in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do (
      if exist "%%I\VC\Auxiliary\Build\vcvars64.bat" (
        call "%%I\VC\Auxiliary\Build\vcvars64.bat" >nul
        goto :vs_ready
      )
    )
  )
)
:vs_ready
clang -O3 -march=x86-64-v3 -mavxvnni -fopenmp -Wno-deprecated-declarations -D_CRT_SECURE_NO_WARNINGS -I"%SRC%" "%SRC%\tests\test_nextgen_suite.c" "%SRC%\qwanto_twla.c" "%SRC%\qwanto_spectral.c" "%SRC%\qwanto_pagedeviction.c" "%SRC%\qwanto_saguro.c" "%SRC%\qwanto_sparsity.c" "%SRC%\qwanto_fused.c" "%SRC%\qwn_container.c" "%SRC%\qwanto_autopilot.c" "%SRC%\qwanto_turboquant.c" "%SRC%\qwanto_thinking.c" "%SRC%\qwn_speculative.c" "%SRC%\qwanto_agentic.c" "%SRC%\qwanto_decode.c" "%SRC%\qwanto_kernels.c" "%SRC%\qwanto_native.c" "%SRC%\qwn_paged_kv.c" -o "%OUT%" -lpsapi libomp.lib
if %ERRORLEVEL% NEQ 0 (echo BUILD FAILED & exit /b 1)
echo Built: %OUT%
endlocal
