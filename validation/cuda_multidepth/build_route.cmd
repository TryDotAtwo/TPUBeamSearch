@echo off
setlocal
if not defined VCToolsInstallDir call "%ProgramFiles(x86)%\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
where cl >nul || exit /b 1
cd /d "%~dp0..\..\.local\cuda_multidepth_df696b7"
for %%d in (.) do cd /d "%%~sd"
set "TMP=%CD%"
set "TEMP=%CD%"
set "DONOR=..\multigpu-df696b7-source"
set "FLAGS=--use-local-env -std=c++17 -arch=sm_86 -DWIN32_LEAN_AND_MEAN -DNOMINMAX -DBEAM_STATE_LOGICAL_BYTES=120 -DBEAM_STATE_PHYSICAL_BYTES=128 -DBEAM_STATE_ALIGNMENT=16 -DBEAM_MOVE_COUNT=2"
if not exist stream2.obj exit /b 2
if not exist stream3.obj exit /b 2
nvcc %FLAGS% -Xcompiler "/Gy,/bigobj" -Xlinker "/OPT:REF" -I "%DONOR%\cuda" -I "%DONOR%\src" -rdc=true "..\..\validation\cuda_multidepth\s2s3_route_oracle.cu" stream2.obj stream3.obj -o s2s3_route_oracle.exe
if errorlevel 1 exit /b 1
echo Built %CD%\s2s3_route_oracle.exe
exit /b 0
