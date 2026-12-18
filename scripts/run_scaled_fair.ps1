# Fair-schedule rerun: the paper's 5-round linear warmup is 10% of its 50 rounds,
# but 83% of a 6-round scaled run, which starves both methods of learning rate.
# This rerun uses a 1-round warmup so the comparison is meaningful.
param(
  [int]$Rounds = 6,
  [int]$Seed = 42,
  [string]$Python = "python",
  [string]$DataRoot = "D:\test-medical\data_prepared",
  [string]$Weights  = "D:\test-medical\weights\vit_base_patch16_224_in21k.safetensors",
  [string]$Runs     = "D:\test-medical\runs"
)
$ErrorActionPreference = 'Stop'
$here = Split-Path -Parent $PSScriptRoot
Push-Location $here
try {
  $common = @("--data_root", $DataRoot, "--scaled", "--seed", $Seed, "--amp",
              "--batch_size", "32", "--batch_size_3d", "8",
              "--eval_batch_size", "64", "--eval_batch_size_3d", "16",
              "--warmup_rounds", "1", "--rounds", $Rounds,
              "--pretrained", $Weights, "--log_every", "300")

  Write-Host "`n=== MOSAIC (warmup=1) ===" -ForegroundColor Cyan
  & $Python train.py --technique mosaic @common --out_dir "$Runs\mosaic_w1_seed$Seed"

  Write-Host "`n=== Joint baseline (warmup=1) ===" -ForegroundColor Cyan
  & $Python train.py --technique joint @common --out_dir "$Runs\joint_w1_seed$Seed"

  & $Python analyze.py --checkpoint "$Runs\mosaic_w1_seed$Seed\best.pt" `
      --data_root $DataRoot --out "$Runs\mosaic_w1_seed$Seed\analysis.json"
  & $Python analyze.py --checkpoint "$Runs\joint_w1_seed$Seed\best.pt" `
      --data_root $DataRoot --out "$Runs\joint_w1_seed$Seed\analysis.json"
}
finally { Pop-Location }
