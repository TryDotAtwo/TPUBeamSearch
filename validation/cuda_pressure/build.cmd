@echo off
setlocal
cd /d "%~dp0..\.."
python validation\cuda_pressure\prepare.py || exit /b 1
if not defined VCToolsInstallDir call "%ProgramFiles(x86)%\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
where cl >nul || exit /b 1
cd /d .local\cuda_pressure_0eafb19
for %%d in (.) do cd /d "%%~sd"
set "TMP=%CD%"
set "TEMP=%CD%"
set "DONOR=..\MultiGPUBeamSearch-upstream"
set "SOURCE=..\..\validation\cuda_pressure"
set "INCLUDES=-I . -I %DONOR%\cuda -I %DONOR%\src -I %DONOR%\tests -I ..\..\validation\cuda_logical_union\no_collectives"
set "FLAGS=--use-local-env -std=c++17 -arch=sm_86 -DWIN32_LEAN_AND_MEAN -DNOMINMAX -DBEAM_STATE_LOGICAL_BYTES=120 -DBEAM_STATE_PHYSICAL_BYTES=128 -DBEAM_STATE_ALIGNMENT=16 -DBEAM_MOVE_COUNT=24 -DBEAM_TEST_UNION_CAPACITY=128"
if /i "%~1"=="--upstream-tests" goto source_tests
for %%f in (stream3 stream4 threshold) do (
    nvcc %FLAGS% -Xcompiler "/Gy,/bigobj" %INCLUDES% -dc "%DONOR%\cuda\%%f.cu" -o %%f.obj
    if errorlevel 1 exit /b 1
)
nvcc %FLAGS% -Xcompiler "/Gy,/bigobj" -Xlinker "/OPT:REF" %INCLUDES% -rdc=true "%SOURCE%\oracle.cu" stream3.obj stream4.obj threshold.obj -o pressure.exe
if errorlevel 1 exit /b 1
echo Built %CD%\pressure.exe
exit /b 0

:source_tests
if not exist stream3.obj exit /b 1
if not exist threshold.obj exit /b 1
nvcc %FLAGS% -Xcompiler "/Gy,/bigobj" %INCLUDES% -rdc=true "%DONOR%\tests\stream3_cuda_tests.cu" "%DONOR%\src\hash.cpp" stream3.obj -o stream3_suite.exe
if errorlevel 1 exit /b 1
stream3_suite.exe || exit /b 1
nvcc %FLAGS% -Xcompiler "/Gy,/bigobj" %INCLUDES% -rdc=true "%DONOR%\tests\threshold_bank_union_cuda_tests.cu" threshold.obj -o threshold_suite.exe
if errorlevel 1 exit /b 1
threshold_suite.exe
exit /b %ERRORLEVEL%
