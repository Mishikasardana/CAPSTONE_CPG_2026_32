# Purely local review tool. No remote operations.
param([string]$Repo = 'D:\SUTRADHAR_1B_CPU\SUTRADHAR_GITHUB_RELEASE_218\repo')
$ErrorActionPreference = 'Stop'
if (-not (Test-Path -LiteralPath (Join-Path $Repo 'README.md'))) { throw "Missing README: $Repo" }
$files = @(Get-ChildItem -LiteralPath $Repo -Recurse -File -Force)
$denied = '*.pt','*.pth','*.safetensors','*.gguf','*.bin','*.npz','*.npy','*.parquet','*.arrow','*.sqlite','*.db','*.zip','*.key','*.pem','.env*'
$unsafe = @($files | Where-Object { $f = $_; ($f.Length -gt 2000000) -or (@($denied | Where-Object { $f.Name -like $_ }).Count -gt 0) })
Write-Host 'SOURCE_ONLY_FILE_COUNT:' $files.Count
Write-Host 'SOURCE_ONLY_BYTES:' (($files | Measure-Object Length -Sum).Sum)
Write-Host 'SUSPICIOUS_FILES_COUNT:' $unsafe.Count
$unsafe | Select-Object FullName, Length | Format-Table -AutoSize
if ($unsafe.Count -gt 0) { throw 'Review suspicious files; do not push.' }
Write-Host 'FILE_SIZE_AND_EXTENSION_SCREEN_PASS (NOT a full secret/license audit)'
