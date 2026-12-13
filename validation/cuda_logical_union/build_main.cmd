@echo off
setlocal
if not defined VCToolsInstallDir call "%ProgramFiles(x86)%\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
where cl >nul || exit /b 1
cd /d "%~dp0..\.."
if not exist .local\multigpu-df696b7-source\cuda\stream4.cu exit /b 2
if not exist .local\cuda_union_df696b7 mkdir .local\cuda_union_df696b7
cd /d .local\cuda_union_df696b7
rem nvcc's Windows helper tools need an ASCII-compatible temp path.
for %%d in (.) do cd /d "%%~sd"
set "TMP=%CD%"
set "TEMP=%CD%"
set "DONOR=..\multigpu-df696b7-source"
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
