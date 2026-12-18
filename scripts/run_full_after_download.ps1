# Wait for the last official archive, then convert it and launch the full
# 18-dataset / 50-round MOSAIC run on the native 224/64 data.
#
#   pwsh -File scripts/run_full_after_download.ps1 -Seed 42
#
# Progress is logged to logs/full_chain.log. Safe to re-run: if the archive is
# already valid it skips the wait; if the prepared dataset already exists the
# conversion is skipped; if a run already exists it appends a new one.
param(
  [string]$Python = "python",
  [int]$Seed = 42,
  [int]$Rounds = 50,
  [string]$RawDir = "D:\test-medical\data_official_raw",
  [string]$DataRoot = "D:\test-medical\data_official",
  [string]$Weights = "D:\test-medical\weights\vit_base_patch16_224_in21k.safetensors",
  [string]$Runs = "D:\test-medical\runs",
  [int]$MaxWaitHours = 16
)

$ErrorActionPreference = 'Stop'
$here = Split-Path -Parent $PSScriptRoot
Push-Location $here
try {
  $want = '50747347e05c87dd3aaf92c49f9f3170'   # organamnist_224.npz
  $file = Join-Path $RawDir 'organamnist_224.npz'
  $deadline = (Get-Date).AddHours($MaxWaitHours)
  $lastSize = -1
  $lastChange = Get-Date

  if (-not (Test-Path $file)) { Write-Host "waiting for $file ..." }
  while ($true) {
    if ((Test-Path $file) -and ((Get-Item $file).Length -gt 1000000)) {
      $h = (Get-FileHash $file -Algorithm MD5).Hash.ToLower()
      if ($h -eq $want) { Write-Host "[ok] $file verified"; break }
    }
    # progress trace: sum of part files
    $parts = Get-ChildItem (Join-Path $RawDir 'organamnist_224.npz.part?') -ErrorAction SilentlyContinue
    $sz = 0; foreach ($p in $parts) { $sz += $p.Length }
    if ($sz -ne $lastSize) { $lastSize = $sz; $lastChange = Get-Date }
    if (((Get-Date) - $lastChange).TotalMinutes -gt 90) { Write-Host "[warn] no download progress for 90 min" }
    if ((Get-Date) -gt $deadline) { throw "timed out waiting for $file after $MaxWaitHours h" }
    Write-Host ("[{0:HH:mm}] waiting... {1:N0} / 1720 MB" -f (Get-Date), ($sz / 1MB))
    Start-Sleep -Seconds 300
  }

  if (-not (Test-Path (Join-Path $DataRoot 'organamnist'))) {
    Write-Host "[1/3] converting OrganAMNIST ..."
    & $Python tools\extract_official.py --raw_dir $RawDir --out_dir $DataRoot --datasets OrganAMNIST
    if ($LASTEXITCODE -ne 0) { throw "extract_official failed" }
  } else {
    Write-Host "[1/3] OrganAMNIST already converted"
  }

  $n = (Get-ChildItem $DataRoot -Directory).Count
  Write-Host "[2/3] prepared datasets: $n / 18"
  if ($n -lt 18) { throw "only $n datasets prepared, refusing to start the full run" }

  Write-Host "[3/3] starting full MOSAIC run (18 datasets x $Rounds rounds, seed $Seed)"
  $out = Join-Path $Runs "full_seed$Seed"
  & $Python train.py --technique mosaic --dataset_group all --rounds $Rounds --seed $Seed `
      --amp --batch_size 32 --batch_size_3d 8 --log_every 500 `
      --data_root $DataRoot --pretrained $Weights --out_dir $out
}
finally { Pop-Location }
