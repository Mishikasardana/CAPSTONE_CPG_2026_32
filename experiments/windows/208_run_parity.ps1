param(
 [string]$Root='D:\SUTRADHAR_1B_CPU',
 [ValidateSet('mkl','lut')][string]$Backend='mkl',
 [ValidateRange(1,8)][int]$Cases=8
)
$ErrorActionPreference='Stop'
$here=Split-Path -Parent $MyInvocation.MyCommand.Path
$py=Join-Path $Root '.venv\Scripts\python.exe'
$checkpoint=Join-Path $Root 'artifacts\packed_ternary_lossless_storage_v1.pt'
$golden=Join-Path $Root 'artifacts\step208_dense_goldens_8x8.npz'
$out=Join-Path $Root ("runs\step208\windows_"+$Backend+"_parity_"+$Cases+"cases.json")
if (-not (Test-Path $golden)) {throw "Missing golden file: $golden. Export on DGX first."}
if (-not (Test-Path $checkpoint)) {throw "Missing SUTRADHAR checkpoint: $checkpoint"}
New-Item -ItemType Directory -Force -Path (Split-Path $out -Parent) | Out-Null
& $py (Join-Path $here '208_windows_parity.py') --root $Root --packed $checkpoint --golden $golden --out $out --backend $Backend --cases $Cases --threads 8 --tile-rows 64
if ($LASTEXITCODE -ne 0) {throw "Windows $Backend parity failed or returned no PASS. See console details; do not mark complete."}
