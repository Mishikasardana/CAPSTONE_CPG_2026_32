$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
$Checkpoint = Join-Path $Root 'artifacts\packed_ternary_lossless_storage_v1.pt'
$Report = Join-Path $Root 'runs\step203\windows_smoke.json'
$ExpectedSha = '8CEDEFF3E84D52C0C6528740C69A621F352001AEFC7E9DF461490A002CD59B8A'
if (-not (Test-Path $Checkpoint)) { throw "Missing SUTRADHAR checkpoint: $Checkpoint" }
if (-not (Test-Path $Report)) { throw "Missing Windows smoke report: $Report" }
$Hash = (Get-FileHash -LiteralPath $Checkpoint -Algorithm SHA256).Hash
$Json = Get-Content -LiteralPath $Report -Raw | ConvertFrom-Json
Write-Host "CHECKPOINT_SHA256: $Hash"
Write-Host "CHECKPOINT_HASH_MATCH: $($Hash -eq $ExpectedSha)"
Write-Host "WINDOWS_CPU_SMOKE_STATUS: $($Json.status)"
Write-Host "BACKEND: $($Json.backend)"
Write-Host "PACKED_LAYERS: $($Json.packed_layers)"
Write-Host "CPU_ONLY: $($Json.cpu_only)"
Write-Host "T_MAC: $($Json.tmac)"
Write-Host "WINDOWS_PEAK_WORKING_SET_BYTES: $($Json.peak_working_set_bytes_windows)"
Write-Host "FORWARD_SECONDS: $($Json.forward_seconds -join ', ')"
if ($Hash -ne $ExpectedSha -or $Json.status -ne 'PASS' -or $Json.packed_layers -ne 64 -or
    $Json.cpu_only -ne $true -or $Json.tmac -ne $false -or
    $Json.backend -ne 'windows_compiled_mkl_transient_dense_row_tiles_not_direct_packed') {
    throw 'EVIDENCE_VERIFICATION_FAILED'
}
Write-Host 'SUTRADHAR_EVIDENCE_VERIFIED'
Write-Host 'NOTE: This reads the previously verified Step 203 report; it does not rerun inference.'
