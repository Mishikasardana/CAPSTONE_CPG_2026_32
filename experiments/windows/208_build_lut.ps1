param([string]$Root = 'D:\SUTRADHAR_1B_CPU')
$ErrorActionPreference='Stop'
$here=Split-Path -Parent $MyInvocation.MyCommand.Path
$py=Join-Path $Root '.venv\Scripts\python.exe'
if (-not (Test-Path $py)) { throw 'Python venv is missing' }
# The standalone parity runner compiles the native DLL only for --backend lut.
# Run the isolated kernel test against a tiny synthetic fixture first.
$devcmd='D:\VSBuildTools2022\Common7\Tools\VsDevCmd.bat'
if (-not (Test-Path $devcmd)) {throw "MSVC developer command missing: $devcmd"}
$lib=Join-Path $here '..\results\208_ternary_group4_lut.dll'
$source=Join-Path $here '..\lut\208_ternary_group4_lut.cpp'
$folder=Split-Path $lib -Parent
New-Item -ItemType Directory -Force -Path $folder | Out-Null
$cmd=Join-Path $folder '208_build_lut.cmd'
@(
 '@echo off',
 'call "'+$devcmd+'" -no_logo -arch=x64 -host_arch=x64 >nul',
 'if errorlevel 1 exit /b 90',
 'cl /nologo /O2 /EHsc /std:c++17 /LD "'+$source+'" /link /OUT:"'+$lib+'"',
 'exit /b %errorlevel%'
) | Set-Content -Path $cmd -Encoding Ascii
& cmd.exe /d /c $cmd
if ($LASTEXITCODE -ne 0) {throw "MSVC LUT compile failed: $LASTEXITCODE"}
& $py (Join-Path $here '..\lut\208_test_lut.py') --lib $lib --out (Join-Path $folder '208_lut_isolated.json')
if ($LASTEXITCODE -ne 0) {throw 'Isolated LUT test failed; do not integrate'}
Write-Host 'LUT_MICROTEST_READY_BUT_FULL_MODEL_NOT_VALIDATED'
