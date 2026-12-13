@echo off
setlocal
if not defined VCToolsInstallDir call "%ProgramFiles(x86)%\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
where cl >nul || exit /b 1
cd /d "%~dp0..\.."
if not exist .local\cuda_union_20261106 mkdir .local\cuda_union_20261106
cd /d .local\cuda_union_20261106
rem nvcc's Windows helper tools also need an ASCII-compatible temp path.
for %%d in (.) do cd /d "%%~sd"
set "TMP=%CD%"
set "TEMP=%CD%"
set "DONOR=..\MultiGPUBeamSearch-upstream"
for /f %%h in ('git -C "%DONOR%" rev-parse HEAD') do set "PIN=%%h"
if not "%PIN%"=="0eafb19369262a7d254058a0b4839bea7dfa3334" exit /b 1
git -C "%DONOR%" diff --quiet HEAD -- cuda src
if errorlevel 1 exit /b 1
set "SOURCE=..\..\validation\cuda_logical_union"
set "FLAGS=--use-local-env -std=c++17 -arch=sm_86 -DWIN32_LEAN_AND_MEAN -DNOMINMAX -DBEAM_STATE_LOGICAL_BYTES=120 -DBEAM_STATE_PHYSICAL_BYTES=128 -DBEAM_STATE_ALIGNMENT=16 -DBEAM_MOVE_COUNT=24"
nvcc %FLAGS% -Xcompiler "/Gy,/bigobj" -I "%DONOR%\src" -dc "%DONOR%\cuda\stream4.cu" -o stream4.obj
if errorlevel 1 exit /b 1
nvcc %FLAGS% -Xcompiler "/Gy,/bigobj" -I "%DONOR%\src" -I "%SOURCE%\no_collectives" -dc "%DONOR%\cuda\threshold.cu" -o threshold.obj
if errorlevel 1 exit /b 1
nvcc %FLAGS% -Xcompiler "/Gy,/bigobj" -Xlinker "/OPT:REF" -I "%DONOR%\cuda" -I "%DONOR%\src" -I "%SOURCE%\no_collectives" -rdc=true "%SOURCE%\oracle.cu" stream4.obj threshold.obj -o oracle.exe
if errorlevel 1 exit /b 1
echo Built %CD%\oracle.exe
exit /b 0
