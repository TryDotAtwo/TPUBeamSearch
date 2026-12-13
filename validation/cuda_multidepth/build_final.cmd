@echo off
setlocal
if not defined VCToolsInstallDir call "%ProgramFiles(x86)%\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
where cl >nul || exit /b 1
cd /d "%~dp0..\.."
if not exist .local\multigpu-df696b7-source\cuda\final_materialize.cu exit /b 2
if not exist .local\cuda_multidepth_df696b7 mkdir .local\cuda_multidepth_df696b7
cd /d .local\cuda_multidepth_df696b7
for %%d in (.) do cd /d "%%~sd"
set "TMP=%CD%"
set "TEMP=%CD%"
set "DONOR=..\multigpu-df696b7-source"
set "FLAGS=--use-local-env -std=c++17 -arch=sm_86 -DWIN32_LEAN_AND_MEAN -DNOMINMAX -DBEAM_STATE_LOGICAL_BYTES=120 -DBEAM_STATE_PHYSICAL_BYTES=128 -DBEAM_STATE_ALIGNMENT=16 -DBEAM_MOVE_COUNT=2"
nvcc %FLAGS% -Xcompiler "/Gy,/bigobj" -I "%DONOR%\src" -dc "%DONOR%\cuda\final_materialize.cu" -o final_materialize.obj
if errorlevel 1 exit /b 1
nvcc %FLAGS% -Xcompiler "/Gy,/bigobj" -Xlinker "/OPT:REF" -I "%DONOR%\cuda" -I "%DONOR%\src" -rdc=true "..\..\validation\cuda_final_oracle.cu" final_materialize.obj -o final_oracle.exe
if errorlevel 1 exit /b 1
echo Built %CD%\final_oracle.exe
exit /b 0
