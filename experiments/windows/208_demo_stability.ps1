param([string]$Root='D:\SUTRADHAR_1B_CPU', [int]$SampleIntervalSeconds=2)
$ErrorActionPreference='Stop'
$here=Split-Path -Parent $MyInvocation.MyCommand.Path
$results=Join-Path $Root 'runs\step208'
New-Item -ItemType Directory -Force -Path $results | Out-Null
$python=Join-Path $Root '.venv\Scripts\python.exe'
if (-not (Test-Path $python)) {throw 'Project Python virtual environment missing'}
$procs = @(Get-CimInstance Win32_Process | Where-Object {
    ($_.CommandLine -match 'demo_server\.py' -and $_.Name -match '^python') -or
    ($_.Name -match '^llama-server' -and $_.CommandLine -match '18157')
})
if ($procs.Count -lt 2) {
    Write-Host 'PROCESS_DIAGNOSTIC:'
    $procs | Select-Object ProcessId,Name,CommandLine | Format-Table -AutoSize
    throw 'Need both running demo_server.py and the Qwen llama-server on port 18157. Start 206_launch_demo.ps1 and check model readiness.'
}
$ids=@($procs | ForEach-Object {[int]$_.ProcessId})
Write-Host 'TRACKING_DEMO_PROCESS_IDS:' ($ids -join ',')
$job=Start-Job -ArgumentList (,$ids),$SampleIntervalSeconds -ScriptBlock {
  param([int[]]$ids,[int]$interval)
  while ($true) {
    $live=@($ids | ForEach-Object { Get-Process -Id $_ -ErrorAction SilentlyContinue })
    if ($live.Count -eq 0) {break}
    $sum=($live | Measure-Object -Property WorkingSet64 -Sum).Sum
    $sumPrivate=($live | Measure-Object -Property PrivateMemorySize64 -Sum).Sum
    [pscustomobject]@{Timestamp=(Get-Date).ToString('o');ProcessCount=$live.Count;SummedWorkingSetBytes=[long]$sum;SummedPrivateBytes=[long]$sumPrivate}
    Start-Sleep -Seconds $interval
  }
}
$pass=$false
try {
  & $python (Join-Path $here '208_demo_probe.py') --out (Join-Path $results 'demo_live.json')
  $pass=($LASTEXITCODE -eq 0)
} finally {
  Stop-Job $job -ErrorAction SilentlyContinue
  $samples=@(Receive-Job $job -ErrorAction SilentlyContinue)
  Remove-Job $job -Force -ErrorAction SilentlyContinue
  if ($samples.Count) {
    $samples | Export-Csv -LiteralPath (Join-Path $results 'demo_workingset_samples.csv') -NoTypeInformation -Encoding UTF8
    $max=($samples | Measure-Object -Property SummedWorkingSetBytes -Maximum).Maximum
    Write-Host 'DEMO_COMBINED_PEAK_SUM_WORKING_SET_BYTES:' $max
    Write-Host 'SAMPLES:' $samples.Count
  } else {Write-Warning 'Memory sampler produced no samples'}
  Write-Host 'MEMORY_SCOPE: browser UI Python plus Qwen server only; SUTRADHAR research model is NOT loaded live by this interface.'
  Write-Host 'MEMORY_NOTE: sum of working sets may double-count shared physical pages; not an exact physical RAM total.'
}
if (-not $pass) {throw 'Demo health test failed; review runs\step208\demo_live.json'}
Write-Host 'WINDOWS_DEMO_STABILITY_PASS'
