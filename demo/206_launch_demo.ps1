param(
    [ValidateRange(1,12)][int]$Threads = 8,
    [int]$UiPort = 18765,
    [int]$LlamaPort = 18157,
    [int]$MaxNewTokens = 192
)
$ErrorActionPreference = 'Stop'
$Demo = $PSScriptRoot
$Root = Split-Path -Parent $Demo
$Python = Join-Path $Root '.venv\Scripts\python.exe'
$Compare = Join-Path $Root 'sutradhar_qwen_comparison_205'
$Tools = Join-Path $Compare 'tools'
$Cache = Join-Path $Compare 'qwen_model_cache'
$Evidence = Join-Path $Root 'runs\step203\windows_smoke.json'

if (-not (Test-Path $Python)) { throw "Existing Python 3.11 environment not found: $Python" }
if (-not (Test-Path $Tools)) { throw "Step 205 llama.cpp tools not found: $Tools" }
$Exe = Get-ChildItem $Tools -Recurse -File -Filter 'llama-server.exe' -ErrorAction SilentlyContinue |
    Select-Object -First 1 -ExpandProperty FullName
if (-not $Exe) { throw "llama-server.exe not found under $Tools" }
if (-not (Test-Path $Cache)) {
    throw "Previous Qwen model cache not found: $Cache (avoid re-downloading; check Step 205 folder)"
}
if (-not (Test-Path $Evidence)) {
    Write-Warning 'Step 203 evidence report absent; demo will label it NOT_FOUND'
}
$env:TEMP = Join-Path $Root 'qwen_temp'
$env:TMP = $env:TEMP
New-Item -ItemType Directory -Force -Path $env:TEMP | Out-Null
Write-Host 'STARTING_CAPSTONE_DEMO: Qwen3.5-4B CPU conversational model + separately labeled SUTRADHAR evidence'
Write-Host "MODEL_CACHE: $Cache"
Write-Host 'PRESS_CTRL_C_TO_CLOSE'
& $Python (Join-Path $Demo 'demo_server.py') `
    --llama-server $Exe --cache $Cache --smoke-report $Evidence `
    --threads $Threads --ui-port $UiPort --llama-port $LlamaPort `
    --max-new-tokens $MaxNewTokens
if ($LASTEXITCODE -ne 0) { throw "Demo launcher returned exit code $LASTEXITCODE" }
