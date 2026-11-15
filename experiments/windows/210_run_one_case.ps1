param([string]$Root='D:\SUTRADHAR_1B_CPU',[ValidateRange(1,8)][int]$Cases=1)
$ErrorActionPreference='Stop'
$py=Join-Path $Root '.venv\Scripts\python.exe'
$here=Split-Path -Parent $MyInvocation.MyCommand.Path
$out=Join-Path $Root ("runs\step210\windows_fullrow_vs_dense_${Cases}cases.json")
if (-not (Test-Path $py)) { throw "Missing Python environment: $py" }
if (Test-Path $out) { throw "Evidence already exists; refusing overwrite: $out" }
New-Item -ItemType Directory -Force -Path (Split-Path -Parent $out) | Out-Null
& $py (Join-Path $here '210_windows_fullrow_vs_dense.py') --root $Root --cases $Cases --threads 8 --out $out
if ($LASTEXITCODE -ne 0) { throw "Step 210 process exited with $LASTEXITCODE" }
