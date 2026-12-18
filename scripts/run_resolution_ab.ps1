# Controlled A/B: does the 28px-reconstructed data hurt compared with the
# official native-resolution MedMNIST+ archives?
# Same architecture, seed, rounds and recipe -- only the input data differs.
param(
  [string]$Python = "python",
  [string]$Weights = "D:\test-medical\weights\vit_base_patch16_224_in21k.safetensors",
  [string]$Runs = "D:\test-medical\runs",
  [int]$Rounds = 20,
  [int]$Seed = 42
)
$ErrorActionPreference = 'Stop'
$here = Split-Path -Parent $PSScriptRoot
Push-Location $here
try {
  $datasets = @('AdrenalMNIST3D', 'VesselMNIST3D')
  $roots = [ordered]@{ 'recon' = 'D:\test-medical\data_prepared'; 'official' = 'D:\test-medical\data_official' }
  foreach ($ds in $datasets) {
    foreach ($tag in $roots.Keys) {
      Write-Host "`n=== $ds / $tag ===" -ForegroundColor Cyan
      & $Python train.py --technique single --datasets $ds --data_root $roots[$tag] `
          --rounds $Rounds --seed $Seed --amp --pretrained $Weights `
          --out_dir "$Runs\ab_$($tag)_$ds" --log_every 100
    }
  }
}
finally { Pop-Location }
