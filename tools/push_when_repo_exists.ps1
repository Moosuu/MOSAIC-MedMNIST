# Wait until a new public GitHub repo appears under the account and push the code.
#
#   pwsh -File tools/push_when_repo_exists.ps1
#
# Polls the public GitHub API for a repo not in the baseline list whose name
# contains "mosaic", then adds it as `origin` and pushes the current branch to
# `main`. Logs everything to logs/push.log. Exits after -MaxHours.
param(
  [string]$RepoDir = "D:\test-medical\mosaic",
  [string]$Owner = "Moosuu",
  [string]$Match = "mosaic",
  [int]$MaxHours = 6,
  [int]$PollSeconds = 120
)
$ErrorActionPreference = 'Continue'
$log = Join-Path (Split-Path -Parent $RepoDir) 'logs\push.log'
New-Item -ItemType Directory -Force -Path (Split-Path -Parent $log) | Out-Null
function Log($m) { "$(Get-Date -Format 'HH:mm:ss') $m" | Tee-Object -FilePath $log -Append }

# repos that existed before we started watching
$baseline = @('hustoj','11602Library-1','11602Library','11-602','DVWA','Machine-Learning',
              'TensorFlow_learning_notes')

$deadline = (Get-Date).AddHours($MaxHours)
while ((Get-Date) -lt $deadline) {
  try {
    $json = & curl.exe -sS -m 25 "https://api.github.com/users/$Owner/repos?per_page=100&sort=created"
    $repos = $json | ConvertFrom-Json
    $cand = $repos | Where-Object { $_.name -notin $baseline -and $_.name -match $Match } |
            Sort-Object created_at -Descending | Select-Object -First 1
  } catch { $cand = $null }

  if ($cand) {
    Log "found repo: $($cand.full_name) (private=$($cand.private))"
    Push-Location $RepoDir
    try {
      git remote remove origin 2>$null
      git remote add origin "git@github.com:$Owner/$($cand.name).git"
      $branch = (git rev-parse --abbrev-ref HEAD).Trim()
      Log "pushing branch $branch -> main"
      $out = git -c core.sshCommand="ssh -o StrictHostKeyChecking=no" push -u origin "${branch}:main" 2>&1
      Log ($out -join ' | ')
      if ($LASTEXITCODE -eq 0) { Log "PUSH OK -> https://github.com/$Owner/$($cand.name)" } else { Log "push failed (exit $LASTEXITCODE)" }
    } finally { Pop-Location }
    exit 0
  }
  Log "no matching repo yet (waiting ${PollSeconds}s)"
  Start-Sleep -Seconds $PollSeconds
}
Log "gave up after $MaxHours h"
