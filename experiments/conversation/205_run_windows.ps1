param(
    [ValidateSet(1,2,3)][int]$PromptsPerLanguage = 2,
    [int]$Threads = 8,
    [int]$MaxTokens = 160
)
$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$project = Split-Path $root -Parent
$python = Join-Path $project '.venv\Scripts\python.exe'
if (-not (Test-Path $python)) { throw "Python environment not found: $python" }
$tools = Join-Path $root 'tools'
New-Item -ItemType Directory -Force $tools | Out-Null
$exe = Get-ChildItem $tools -Recurse -Filter 'llama-server.exe' -ErrorAction SilentlyContinue | Select-Object -First 1 -ExpandProperty FullName
$appMode = $false
if (-not $exe) {
    $exe = Get-ChildItem $tools -Recurse -Filter 'llama.exe' -ErrorAction SilentlyContinue | Select-Object -First 1 -ExpandProperty FullName
    if ($exe) { $appMode = $true }
}
if (-not $exe) {
    Write-Host 'LLAMA_SERVER_NOT_FOUND: downloading official CPU-only x64 release on D:'
    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
    $release = Invoke-RestMethod -Uri 'https://api.github.com/repos/ggml-org/llama.cpp/releases/latest' -Headers @{ 'User-Agent' = 'SUTRADHAR-ModelComparison' }
    $asset = $release.assets | Where-Object { $_.name -match 'bin-win-cpu-x64\.zip$' } | Select-Object -First 1
    if (-not $asset) { throw 'Windows CPU release asset not found. Download current llama-bin-win-cpu-x64.zip from https://github.com/ggml-org/llama.cpp/releases to the tools folder, extract it, and rerun.' }
    $zip = Join-Path $tools $asset.name
    Write-Host "DOWNLOADING_LLAMA_CPP: $($asset.browser_download_url)"
    Invoke-WebRequest -Uri $asset.browser_download_url -OutFile $zip -UseBasicParsing
    Expand-Archive -LiteralPath $zip -DestinationPath $tools -Force
    $exe = Get-ChildItem $tools -Recurse -Filter 'llama-server.exe' | Select-Object -First 1 -ExpandProperty FullName
    if (-not $exe) {
        $exe = Get-ChildItem $tools -Recurse -Filter 'llama.exe' | Select-Object -First 1 -ExpandProperty FullName
        if ($exe) { $appMode = $true }
    }
    if (-not $exe) { throw 'Neither llama-server.exe nor llama.exe was found after extracting release.' }
}
Write-Host "LLAMA_EXE: $exe"
Write-Host 'MODEL_DOWNLOAD_CACHE_ON_D: '
Write-Host (Join-Path $root 'qwen_model_cache')
$cmd = @(
    (Join-Path $root '205_compare_qwen_windows.py'),
    '--server', $exe,
    '--per-group', "$PromptsPerLanguage",
    '--threads', "$Threads",
    '--max-tokens', "$MaxTokens",
    '--out', (Join-Path $root 'results')
)
if ($appMode) { $cmd += '--llama-app' }
& $python @cmd
if ($LASTEXITCODE -ne 0) { throw "Qwen comparison failed with exit code $LASTEXITCODE. Inspect results\server_logs; partial results remain available." }
Write-Host 'STEP205_QWEN_COMPARISON_COMPLETE'
