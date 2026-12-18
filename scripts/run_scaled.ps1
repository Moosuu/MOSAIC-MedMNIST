# Reproduce the paper's core comparison on the 9-dataset scaled subset.
#   mosaic (MoS + cyclic + teacher)  vs  joint (shared adapter, mixed batches)  vs  single
# Usage: pwsh -File scripts/run_scaled.ps1 [-Rounds 12] [-RoundsSingle 8] [-Seed 42]
param(
  [int]$Rounds = 12,
  [int]$RoundsSingle = 8,
  [int]$Seed = 42,
  [string]$Python = "python",
  [string]$DataRoot = "..\data_prepared",
  [string]$Weights  = "..\weights\vit_base_patch16_224_in21k.safetensors",
  [string]$Runs     = "runs"
)

$ErrorActionPreference = 'Stop'
$here = Split-Path -Parent $PSScriptRoot
Push-Location $here
try {
  $common = @(
    "--data_root", $DataRoot,
    "--scaled",
    "--seed", $Seed,
    "--amp",
    "--batch_size", "32",
    "--eval_batch_size", "64"
  )
  if (Test-Path $Weights) { $common += @("--pretrained", $Weights) }

  Write-Host "`n=== 1/3 MOSAIC (cyclic + MoS adapters + EMA teacher) ===" -ForegroundColor Cyan
  & $Python train.py --technique mosaic @common --rounds $Rounds --out_dir "$Runs\mosaic_seed$Seed" --log_every 200

  Write-Host "`n=== 2/3 Joint baseline (single shared adapter, mixed batches) ===" -ForegroundColor Cyan
  & $Python train.py --technique joint @common --rounds $Rounds --out_dir "$Runs\joint_seed$Seed" --log_every 200

  Write-Host "`n=== 3/3 Single-task upper reference (one model per dataset) ===" -ForegroundColor Cyan
  & $Python train.py --technique single @common --rounds $RoundsSingle --out_dir "$Runs\single_seed$Seed" --log_every 200

  Write-Host "`n=== Representation analysis (CKA / weight cosine) ===" -ForegroundColor Cyan
  & $Python analyze.py --checkpoint "$Runs\mosaic_seed$Seed\best.pt" --data_root $DataRoot `
      --out "$Runs\mosaic_seed$Seed\analysis.json"
  if (Test-Path "$Runs\joint_seed$Seed\best.pt") {
    & $Python analyze.py --checkpoint "$Runs\joint_seed$Seed\best.pt" --data_root $DataRoot `
        --out "$Runs\joint_seed$Seed\analysis.json"
  }
}
finally { Pop-Location }
