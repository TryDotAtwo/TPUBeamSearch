@echo off
setlocal
rem Run from the TPUBeamSearch root. Arguments: reference checkout, output directory.
set "BEAM_ORACLE_SOURCE=%~1"
if not defined BEAM_ORACLE_SOURCE set "BEAM_ORACLE_SOURCE=.local\MultiGPUBeamSearch-upstream"
set "BEAM_ORACLE_OUTPUT=%~2"
if not defined BEAM_ORACLE_OUTPUT set "BEAM_ORACLE_OUTPUT=.local"
if not exist "%BEAM_ORACLE_SOURCE%\src\stream4.cpp" (
    echo Missing MultiGPUBeamSearch checkout at "%BEAM_ORACLE_SOURCE%". 1>&2
    exit /b 1
)
git -C "%BEAM_ORACLE_SOURCE%" rev-parse HEAD || exit /b 1
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
if not exist "%BEAM_ORACLE_OUTPUT%" mkdir "%BEAM_ORACLE_OUTPUT%" || exit /b 1
cl /nologo /EHsc /std:c++17 /DBEAM_STATE_LOGICAL_BYTES=120 /DBEAM_STATE_PHYSICAL_BYTES=128 /DBEAM_STATE_ALIGNMENT=16 /DBEAM_MOVE_COUNT=24 ^
    /I "%BEAM_ORACLE_SOURCE%\src" tests\beam_source_oracle.cpp "%BEAM_ORACLE_SOURCE%\src\hash.cpp" ^
    "%BEAM_ORACLE_SOURCE%\src\state.cpp" "%BEAM_ORACLE_SOURCE%\src\stream4.cpp" "%BEAM_ORACLE_SOURCE%\src\stream3.cpp" ^
    /Fe:"%BEAM_ORACLE_OUTPUT%\beam_source_oracle.exe" /Fo"%BEAM_ORACLE_OUTPUT%\\"
exit /b %errorlevel%
