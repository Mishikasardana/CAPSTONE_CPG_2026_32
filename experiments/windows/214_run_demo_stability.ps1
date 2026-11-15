param(
  [ValidateSet('All','Punjabi')][string]$Scope='All',
  [string]$Root='D:\SUTRADHAR_1B_CPU'
)
$ErrorActionPreference='Stop'
$python = Join-Path $Root '.venv\Scripts\python.exe'
$test = Join-Path $PSScriptRoot '214_demo_stability.py'
if (-not (Test-Path -LiteralPath $python)) { throw "Python environment absent: $python" }
if (-not (Test-Path -LiteralPath $test)) { throw "Step 214 Python script absent: $test" }

# Test-NetConnection/actual TCP handshakes can work even when Get-NetTCPConnection
# enumeration is unavailable to the current PowerShell process.
function Test-LocalTcp([int]$Port) {
  $client = New-Object System.Net.Sockets.TcpClient
  $pending = $null
  try {
    $pending = $client.BeginConnect('127.0.0.1', $Port, $null, $null)
    if (-not $pending.AsyncWaitHandle.WaitOne(3000, $false)) { return $false }
    $client.EndConnect($pending)
    return $true
  } catch { return $false }
  finally {
    if ($null -ne $pending) { $pending.AsyncWaitHandle.Close() }
    $client.Close()
  }
}

# Resolve actual listener PIDs. Try Get-NetTCPConnection, netstat, then CIM.
function Get-ListenerPid([int]$Port) {
  $found = @()
  try {
    $hits = @(Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction Stop)
    $found += @($hits | ForEach-Object { $_.OwningProcess } | Where-Object { $_ -gt 0 })
  } catch {
    Write-Host "LISTENER_LOOKUP_INFO port=$Port method=Get-NetTCPConnection unavailable"
  }
  if ($found.Count -eq 0) {
    try {
      $lines = @(& "$env:SystemRoot\System32\netstat.exe" -ano -p TCP 2>$null)
      foreach ($line in $lines) {
        if ($line -match '^\s*TCP\s+(\S+)\s+\S+\s+LISTENING\s+(\d+)\s*$') {
          $localAddress = $Matches[1]
          $processId = [int]$Matches[2]
          if ($localAddress -match ":$Port`$") { $found += $processId }
        }
      }
    } catch {
      Write-Host "LISTENER_LOOKUP_INFO port=$Port method=netstat unavailable"
    }
  }
  return @($found | Where-Object { $_ -gt 0 } | Sort-Object -Unique)
}

$uiReady = Test-LocalTcp 18765
$backendReady = Test-LocalTcp 18157
Write-Host "TCP_CONNECT port=18765 success=$uiReady"
Write-Host "TCP_CONNECT port=18157 success=$backendReady"
if (-not $uiReady) {
  throw 'Demo HTTP port 18765 is not accepting connections at this moment; inspect the Step 206 launcher console.'
}
if (-not $backendReady) {
  Write-Warning 'Qwen backend port 18157 is unavailable. Continuing to capture the API error response rather than misreporting a port-owner failure.'
}

$uiPids = @(Get-ListenerPid 18765)
$backendPids = @(Get-ListenerPid 18157)
Write-Host 'LISTENER_PIDS_18765:' ($uiPids -join ',')
Write-Host 'LISTENER_PIDS_18157:' ($backendPids -join ',')

# CIM fallback is specific to the two processes we intend to measure.
try {
  $running = @(Get-CimInstance Win32_Process -ErrorAction Stop | Where-Object {
    (($_.Name -match '^python(?:w)?\.exe$') -and ($_.CommandLine -match 'demo_server\.py')) -or
    (($_.Name -match '^llama-server\.exe$') -and ($_.CommandLine -match '(?:--port\s+|--port=)18157'))
  })
  $cimPids = @($running | Select-Object -ExpandProperty ProcessId)
  Write-Host 'CIM_DEMO_PIDS:' ($cimPids -join ',')
} catch {
  Write-Warning "Could not enumerate demo processes through CIM: $($_.Exception.Message)"
  $cimPids = @()
}
$ids = @($uiPids + $backendPids + $cimPids | Where-Object { $_ -gt 0 } | Sort-Object -Unique)
Write-Host 'TRACKED_DEMO_PIDS:' ($ids -join ',')
if ($ids.Count -lt 2) {
  Write-Warning 'Fewer than two demo process IDs found; requests will run, but memory validation will be INCOMPLETE rather than a false PASS.'
}

$result = Join-Path $Root 'runs\step214\demo_stability.json'
$scopeArg = if ($Scope -eq 'Punjabi') {'pa'} else {'all'}
Write-Host 'STEP214_BEGIN' 'SCOPE' $Scope
& $python $test --pids ($ids -join ',') --scope $scopeArg --out $result
$exit = $LASTEXITCODE
if ($exit -ne 0) {
  Write-Host 'STEP214_DIAGNOSTIC: The request or memory test did not PASS.'
  $log = Join-Path $Root 'sutradhar_capstone_demo_206\run_logs\qwen3.5_server.log'
  if (Test-Path -LiteralPath $log) {
    Write-Host 'BACKEND_LOG_LAST_45_LINES (review for private text before sharing):'
    Get-Content -LiteralPath $log -Tail 45 | Out-Host
  }
  throw "Step 214 failed; inspect $result"
}
Write-Host 'WINDOWS_DEMO_STABILITY_PASS'
