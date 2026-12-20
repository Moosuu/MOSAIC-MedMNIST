# Full reproduction run: 18 datasets x 50 rounds on the official 224/64 archives.
#   pwsh -File scripts/run_full_seed.ps1 -Seed 123
param(
  [int]$Seed = 123,
  [int]$Rounds = 50,
  [string]$Python = "python",
  [string]$DataRoot = "D:\test-medical\data_official",
  [string]$Weights  = "D:\test-medical\weights\vit_base_patch16_224_in21k.safetensors",
  [string]$Runs     = "D:\test-medical\runs"
)
$ErrorActionPreference = 'Stop'
$here = Split-Path -Parent $PSScriptRoot
Push-Location $here
try {
  $out = Join-Path $Runs "full_seed$Seed"
  Write-Host "starting full MOSAIC run: seed=$Seed rounds=$Rounds -> $out"
  & $Python train.py --technique mosaic --dataset_group all --rounds $Rounds --seed $Seed `
      --amp --batch_size 32 --batch_size_3d 8 --log_every 500 `
      --data_root $DataRoot --pretrained $Weights --out_dir $out
}
finally { Pop-Location }
