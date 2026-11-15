param(
  [string]$RepoUrl = 'https://github.com/Mishikasardana/ICDE_2027_LLM.git',
  [string]$StagingRoot = 'D:\SUTRADHAR_1B_CPU\SUTRADHAR_GITHUB_RELEASE_221\repo',
  [string]$Checkout = 'D:\SUTRADHAR_1B_CPU\ICDE_2027_LLM_checkout_221',
  [string]$Branch = 'sutradhar-artifact-review-221-2026-11-15'
)
$ErrorActionPreference='Stop'
if (!(Test-Path -LiteralPath (Join-Path $StagingRoot 'README.md'))) {throw "Source package not found at $StagingRoot"}
if (!(Get-Command git -ErrorAction SilentlyContinue)) {throw 'git not found; install git and authenticate first.'}
$paths=@('README.md','RUNBOOK.md','.gitignore','docs','src','dgx_workspace','experiments','scripts','demo')
if (!(Test-Path -LiteralPath $Checkout)) {
  & git clone -- $RepoUrl $Checkout
  if ($LASTEXITCODE -ne 0) {throw 'Unable to clone. Verify account authorization and repository URL.'}
}
Push-Location $Checkout
try {
  & git rev-parse --is-inside-work-tree | Out-Null
  if ($LASTEXITCODE -ne 0) {throw 'Checkout is not a git worktree.'}
  $changes=@(& git status --porcelain)
  if ($LASTEXITCODE -ne 0 -or $changes.Count -gt 0) {throw 'Checkout contains uncommitted changes; stop and review.'}
  & git fetch origin
  if ($LASTEXITCODE -ne 0) {throw 'git fetch failed.'}
  & git switch -c $Branch
  if ($LASTEXITCODE -ne 0) {throw 'Branch name already exists or switch failed; choose a new branch name.'}

  # Copy files by their relative paths. Copying whole directories into existing
  # remote folders may create unintended docs/docs or src/src nested trees.
  $stagePrefix = $StagingRoot.TrimEnd([char]'\', [char]'/') + [IO.Path]::DirectorySeparatorChar
  foreach($srcFile in Get-ChildItem -LiteralPath $StagingRoot -Recurse -File -Force) {
    if (!$srcFile.FullName.StartsWith($stagePrefix, [StringComparison]::OrdinalIgnoreCase)) {
      throw "Unexpected source path: $($srcFile.FullName)"
    }
    $relative = $srcFile.FullName.Substring($stagePrefix.Length)
    $destination = Join-Path $Checkout $relative
    $destinationFolder = Split-Path -Parent $destination
    if (!(Test-Path -LiteralPath $destinationFolder)) {
      New-Item -ItemType Directory -Path $destinationFolder -Force | Out-Null
    }
    Copy-Item -LiteralPath $srcFile.FullName -Destination $destination -Force
  }
  & git add -- $paths
  if ($LASTEXITCODE -ne 0) {throw 'git add failed'}
  $changed=@(& git diff --cached --name-only --diff-filter=ACMRT)
  if ($LASTEXITCODE -ne 0 -or $changed.Count -eq 0) {throw 'Nothing staged. Stop.'}
  $blocked='(?i)(\.pt$|\.pth$|\.safetensors$|\.gguf$|\.bin$|\.npz$|\.npy$|\.parquet$|\.arrow$|\.zip$|\.dll$|\.exe$|\.pem$|\.key$|\.env($|\.)|(^|/)(datasets|private|checkpoints|artifacts|runs|logs)/)'
  foreach($file in $changed) {
    if ($file -match $blocked) {throw "Blocked staged artifact: $file"}
    $item=Get-Item -LiteralPath (Join-Path $Checkout $file) -ErrorAction SilentlyContinue
    if ($item -and $item.Length -gt 2MB) {throw "Staged file larger than 2 MiB: $file"}
  }
  Write-Host '=== STAGED FILE SUMMARY ==='
  & git diff --cached --stat
  & git status --short
  Write-Host '=== REVIEW ALL CHANGES ==='
  Write-Host 'Review the full diff with: git diff --cached'
  Write-Host 'Review privacy, patent disclosure, model attribution, license and secret scan.'
  $confirm=Read-Host 'Type I_VERIFIED_PRIVATE only if GitHub repository visibility is PRIVATE'
  if ($confirm -cne 'I_VERIFIED_PRIVATE') {Write-Host 'STOPPED_UNPUBLISHED';return}
  $confirm=Read-Host 'Type COMMIT after reviewing the staged contents and rights'
  if ($confirm -cne 'COMMIT') {Write-Host 'STOPPED_UNCOMMITTED';return}
  & git commit -m 'Add SUTRADHAR research code archive, experimental results and documented limitations'
  if ($LASTEXITCODE -ne 0) {throw 'Commit failed'}
  $confirm=Read-Host 'Type PUSH to publish only this new review branch (not main)'
  if ($confirm -cne 'PUSH') {Write-Host 'LOCAL_COMMIT_CREATED_NOT_PUSHED';return}
  & git push -u origin $Branch
  if ($LASTEXITCODE -ne 0) {throw 'Push failed: confirm remote branch permissions.'}
  Write-Host ('PUSHED_NEW_REVIEW_BRANCH ' + $Branch)
} finally {Pop-Location}
