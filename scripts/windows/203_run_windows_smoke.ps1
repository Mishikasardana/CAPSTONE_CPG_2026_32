$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root
$Python = Join-Path $Root '.venv\Scripts\python.exe'
$Packed = Join-Path $Root 'artifacts\packed_ternary_lossless_storage_v1.pt'
if (-not (Test-Path $Python)) { throw 'Missing .venv; run 203_prepare_windows.ps1 -Install' }
if (-not (Test-Path $Packed)) { throw ('Missing packed artifact: ' + $Packed) }
$out = Join-Path $Root 'runs\step203\windows_smoke.json'
$lib = Join-Path $Root 'runs\step203\sutradhar_tiled_mkl.dll'
if (Test-Path $out) { throw ('Existing report; do not overwrite: ' + $out) }
& $Python 'external_sources\203_sutradhar_windows_compiled_mkl_smoke_v1.py' `
  --packed $Packed --threads 4 --tokens 4 --new-tokens 2 --eos-id 1 `
  --tile-rows 64 --lib $lib --out $out
if ($LASTEXITCODE -ne 0) { throw ('Windows inference failed: ' + $LASTEXITCODE) }
