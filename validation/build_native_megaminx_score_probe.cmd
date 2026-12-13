@echo off
setlocal EnableExtensions
for %%I in (.) do cd /d "%%~sI"
if not exist .local\nvcc-temp mkdir .local\nvcc-temp
set "TEMP=%CD%\.local\nvcc-temp"
set "TMP=%TEMP%"
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
nvcc -v -std=c++17 -O2 -arch=sm_86 --expt-relaxed-constexpr --use-local-env -allow-unsupported-compiler -Xcompiler /EHsc -Xcompiler /utf-8 ^
  -DBEAM_HAS_CUTLASS=1 -DBEAM_STATE_LOGICAL_BYTES=120 -DBEAM_STATE_PHYSICAL_BYTES=128 ^
  -DBEAM_STATE_ALIGNMENT=16 -DBEAM_MOVE_COUNT=24 ^
  -I .local/MultiGPUBeamSearch-upstream/src -I .local/MultiGPUBeamSearch-upstream/cuda ^
  -I .local/cutlass-wheel-extracted/cutlass_library/source/include ^
  validation/native_megaminx_score_probe.cu .local/MultiGPUBeamSearch-upstream/cuda/stream1.cu ^
  -o .local/native-megaminx-score-probe-c6.exe >.local/native-probe-build.log 2>&1
exit /b %errorlevel%
