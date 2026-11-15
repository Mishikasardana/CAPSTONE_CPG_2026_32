param([string]$Root='D:\SUTRADHAR_1B_CPU',[ValidateRange(1,8)][int]$Cases=1)
$ErrorActionPreference='Stop'
$py=Join-Path $Root '.venv\Scripts\python.exe'
$here=Split-Path -Parent $MyInvocation.MyCommand.Path
$out=Join-Path $Root ("runs\step209\windows_local_dense_vs_mkl_${Cases}cases.json")
if (-not (Test-Path $py)) { throw "Python environment missing: $py" }
if (Test-Path $out) { throw "Output already exists: $out (do not overwrite evidence)" }
New-Item -ItemType Directory -Force -Path (Split-Path -Parent $out) | Out-Null
& $py (Join-Path $here '209_windows_local_dense_vs_mkl.py') --root $Root --cases $Cases --threads 8 --out $out
if ($LASTEXITCODE -ne 0) { throw "Step 209 diagnostic failed, exit $LASTEXITCODE" }
