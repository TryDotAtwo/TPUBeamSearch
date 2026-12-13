@echo off
setlocal
if not defined VCToolsInstallDir call "%ProgramFiles(x86)%\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
where cl >nul || exit /b 1
cd /d "%~dp0..\.."
if not exist .local\multigpu-4fad51-source\cuda\stream4.cu exit /b 2
if not exist .local\cuda_multidepth_4fad51 mkdir .local\cuda_multidepth_4fad51
cd /d .local\cuda_multidepth_4fad51
for %%d in (.) do cd /d "%%~sd"
set "TMP=%CD%"
set "TEMP=%CD%"
set "DONOR=..\multigpu-4fad51-source"
set "TOOLS=..\..\validation"
set "FLAGS=--use-local-env -std=c++17 -arch=sm_86 -DWIN32_LEAN_AND_MEAN -DNOMINMAX -DBEAM_STATE_LOGICAL_BYTES=120 -DBEAM_STATE_PHYSICAL_BYTES=128 -DBEAM_STATE_ALIGNMENT=16 -DBEAM_MOVE_COUNT=2 -DBEAM_EXPERIMENTAL_DIRTY_MERGE=0"
for %%f in (stream2 stream3 stream4 threshold final_materialize) do (
    nvcc %FLAGS% -Xcompiler "/Gy,/bigobj" -I "%DONOR%\src" -I "%TOOLS%\cuda_logical_union\no_collectives" -dc "%DONOR%\cuda\%%f.cu" -o %%f.obj
    if errorlevel 1 exit /b 1
)
for %%f in (s2s3_oracle s2s3_route_oracle) do (
    nvcc %FLAGS% -Xcompiler "/Gy,/bigobj" -Xlinker "/OPT:REF" -I "%DONOR%\cuda" -I "%DONOR%\src" -rdc=true "%TOOLS%\cuda_multidepth\%%f.cu" stream2.obj stream3.obj -o %%f.exe
    if errorlevel 1 exit /b 1
)
nvcc %FLAGS% -Xcompiler "/Gy,/bigobj" -Xlinker "/OPT:REF" -I "%DONOR%\cuda" -I "%DONOR%\src" -I "%TOOLS%\cuda_logical_union\no_collectives" -rdc=true "%TOOLS%\cuda_logical_union\oracle.cu" stream4.obj threshold.obj -o union_oracle.exe
if errorlevel 1 exit /b 1
nvcc %FLAGS% -Xcompiler "/Gy,/bigobj" -Xlinker "/OPT:REF" -I "%DONOR%\cuda" -I "%DONOR%\src" -rdc=true "%TOOLS%\cuda_final_oracle.cu" final_materialize.obj -o final_oracle.exe
if errorlevel 1 exit /b 1
echo Built pinned 4fad51 default-path CUDA adapters in %CD%
exit /b 0
