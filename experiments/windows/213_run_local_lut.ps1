param([string]$Root='D:\SUTRADHAR_1B_CPU',[ValidateRange(1,8)][int]$Cases=2)
$ErrorActionPreference='Stop'
$py=Join-Path $Root '.venv\Scripts\python.exe'
$here=Split-Path -Parent $MyInvocation.MyCommand.Path
$out=Join-Path $Root ("runs\step213\windows_lut_vs_dense_${Cases}cases.json")
if (-not (Test-Path $py)) {throw "Missing Python: $py"}
if (Test-Path $out) {throw "Existing evidence not overwritten: $out"}
if (-not (Test-Path (Join-Path $Root 'sutradhar_capstone_verification_208\results\208_ternary_group4_lut.dll'))) {throw 'Step 212 LUT DLL not found; run 208_build_lut.ps1'}
New-Item -ItemType Directory -Force -Path (Split-Path -Parent $out) | Out-Null
& $py (Join-Path $here '213_windows_local_lut_vs_dense.py') --root $Root --cases $Cases --threads 8 --out $out
if ($LASTEXITCODE -ne 0) {throw "LUT full-model parity did not PASS (or runtime error); read report: $out"}
