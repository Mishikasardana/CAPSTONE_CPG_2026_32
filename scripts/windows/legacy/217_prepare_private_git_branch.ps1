param(
  [string]$RepoUrl = 'https://github.com/Mishikasardana/ICDE_2027_LLM.git',
  [string]$StagingRoot = 'D:\SUTRADHAR_1B_CPU\SUTRADHAR_GITHUB_RELEASE_218\repo',
  [string]$Checkout = 'D:\SUTRADHAR_1B_CPU\ICDE_2027_LLM_checkout',
  [string]$Branch = 'sutradhar-source-review-218-2026-11-15'
)
$ErrorActionPreference='Stop'
if (-not (Test-Path -LiteralPath (Join-Path $StagingRoot 'README.md'))) { throw "Staging README missing: $StagingRoot" }
if (-not (Get-Command git -ErrorAction SilentlyContinue)) {throw 'Git is not installed.'}
if (-not (Test-Path -LiteralPath $Checkout)) {
  & git clone -- $RepoUrl $Checkout
  if ($LASTEXITCODE -ne 0) {throw 'Git clone failed. Check private-repo access; do not overwrite existing work.'}
}
Push-Location $Checkout
try {
  & git status --porcelain
  if ($LASTEXITCODE -ne 0) {throw 'Git checkout invalid.'}
  $dirty=@(& git status --porcelain)
  if ($dirty.Count) {throw 'Local checkout has changes. Review them manually before staging.'}
  & git fetch origin
  if ($LASTEXITCODE -ne 0) {throw 'Cannot fetch remote.'}
  & git switch -c $Branch
  if ($LASTEXITCODE -ne 0) {throw 'Cannot create branch (perhaps it exists). Stop and inspect.'}
  # Copy-Item -LiteralPath wildcard is not expanded in PS5.1; copy each direct item explicitly.
  foreach ($item in Get-ChildItem -LiteralPath $StagingRoot -Force) {
     Copy-Item -LiteralPath $item.FullName -Destination (Join-Path $Checkout $item.Name) -Recurse -Force
  }
  & git add -- README.md RUNBOOK.md .gitignore docs demo src experiments scripts
  if ($LASTEXITCODE -ne 0) {throw 'git add failed'}
  Write-Host '--- REVIEW STAGED CHANGES ---'
  & git diff --cached --stat
  & git status --short
  Write-Host '--- PENDING SECRET AUDIT: verify no tokens, addresses, confidential code, checkpoints or private logs ---'
  $answer=Read-Host "Type COMMIT only if you reviewed the staged diff and project rights (anything else exits)"
  if ($answer -cne 'COMMIT') { Write-Host 'STOPPED_WITHOUT_COMMIT_OR_PUSH';return }
  & git commit -m 'Add SUTRADHAR CPU research sources, verified results and demo documentation'
  if ($LASTEXITCODE -ne 0) {throw 'git commit failed'}
  $push=Read-Host 'Type PUSH to publish this NEW BRANCH to your private remote (not main)'
  if ($push -cne 'PUSH') {Write-Host 'LOCAL_COMMIT_ONLY';return}
  & git push -u origin $Branch
  if ($LASTEXITCODE -ne 0) {throw 'Push failed. Remote may reject permissions or branch rules.'}
  Write-Host 'PUSHED_BRANCH' $Branch
} finally { Pop-Location }
