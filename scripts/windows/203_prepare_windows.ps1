param(
  [switch]$Install
)
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root
$Venv = Join-Path $Root '.venv'
$VenvPy = Join-Path $Venv 'Scripts\python.exe'
$Python311 = Join-Path $env:LOCALAPPDATA 'Programs\Python\Python311\python.exe'

Write-Host 'SUTRADHAR_WINDOWS_STEP203_PREPARE'
Write-Host ('ROOT: ' + $Root)
$VsWhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
$VsInstall = ''
if (Test-Path $VsWhere) {
  $VsInstall = (& $VsWhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath | Select-Object -First 1)
}
if ([string]::IsNullOrWhiteSpace($VsInstall)) {
  Write-Host 'MSVC_CXX_TOOLSET: NOT_FOUND'
  Write-Host 'ACTION: Open Visual Studio Installer > Modify Community 2022 > Desktop development with C++ > Install.'
  Write-Host 'This is different from simply having Visual Studio Community installed.'
  exit 3
}
$DevCmd = Join-Path $VsInstall 'Common7\Tools\VsDevCmd.bat'
if (-not (Test-Path $DevCmd)) { throw "VsDevCmd missing: $DevCmd" }
Write-Host ('MSVC_CXX_TOOLSET: ' + $DevCmd)

if ($Install) {
  if (-not (Test-Path $VenvPy)) {
    if (-not (Test-Path $Python311)) { throw "Python 3.11 executable missing: $Python311" }
    & $Python311 -m venv $Venv
    if ($LASTEXITCODE -ne 0) { throw 'Failed to create Python 3.11 venv' }
  }
  & $VenvPy -m pip install --upgrade pip
  if ($LASTEXITCODE -ne 0) { throw 'pip upgrade failed' }
  & $VenvPy -m pip install 'numpy==1.26.4'
  if ($LASTEXITCODE -ne 0) { throw 'NumPy installation failed' }
  & $VenvPy -m pip install 'torch==2.4.1' --index-url 'https://download.pytorch.org/whl/cpu'
  if ($LASTEXITCODE -ne 0) { throw 'CPU PyTorch installation failed' }
  & $VenvPy -m pip install 'mkl==2026.1.0' 'mkl-devel==2026.1.0'
  if ($LASTEXITCODE -ne 0) { throw 'MKL installation failed' }
}

if (-not (Test-Path $VenvPy)) {
  Write-Host 'VENV: NOT_FOUND'
  Write-Host 'ACTION: Rerun this script with -Install'
  exit 4
}
& $VenvPy -c 'import sys, numpy, torch; print("PYTHON:",sys.version.split()[0]); print("NUMPY:",numpy.__version__); print("TORCH:",torch.__version__); print("CUDA_AVAILABLE:",torch.cuda.is_available())'
if ($LASTEXITCODE -ne 0) { throw 'Missing/incompatible Python dependencies. Rerun -Install' }
Write-Host 'MKL_IMPORT_LIBRARIES:'
$MkLibs = @(Get-ChildItem -Path $Venv -Filter 'mkl_rt*.lib' -File -Recurse -ErrorAction SilentlyContinue | Select-Object -First 10 -ExpandProperty FullName)
$MkDlls = @(Get-ChildItem -Path $Venv -Filter 'mkl_rt*.dll' -File -Recurse -ErrorAction SilentlyContinue | Select-Object -First 10 -ExpandProperty FullName)
$MkLibs | ForEach-Object { Write-Host $_ }
Write-Host 'MKL_RUNTIME_DLLS:'
$MkDlls | ForEach-Object { Write-Host $_ }
if ($MkLibs.Count -eq 0 -or $MkDlls.Count -eq 0) {
  Write-Host 'MKL_FILES_MISSING: Check the wheel installation paths; do not attempt native compile yet.'
  exit 5
}
Write-Host 'STEP203_DEPENDENCIES_READY'
if (-not (Test-Path (Join-Path $Root 'artifacts\packed_ternary_lossless_storage_v1.pt'))) {
  Write-Host 'PACKED_CHECKPOINT: NOT_TRANSFERRED (expected; transfer separately)'
} else {
  Write-Host 'PACKED_CHECKPOINT: PRESENT'
}
