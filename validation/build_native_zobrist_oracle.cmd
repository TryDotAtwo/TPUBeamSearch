@echo off
call "%ProgramFiles(x86)%\Microsoft Visual Studio\2022\BuildTools\Common7\Tools\VsDevCmd.bat" -arch=x64 -host_arch=x64 >nul
if errorlevel 1 exit /b %errorlevel%
cl.exe /nologo /EHsc /std:c++17 /DBEAM_STATE_LOGICAL_BYTES=%1 /DBEAM_STATE_PHYSICAL_BYTES=%2 /DBEAM_STATE_ALIGNMENT=16 /DBEAM_MOVE_COUNT=2 /I..\MultiGPUBeamSearch-upstream\src ..\..\validation\native_zobrist_oracle.cpp ..\MultiGPUBeamSearch-upstream\src\hash.cpp /Fe:oracle.exe /link /STACK:8388608
exit /b %errorlevel%
