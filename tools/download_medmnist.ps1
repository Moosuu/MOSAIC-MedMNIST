# Download the 18 MedMNIST v2 originals (28px) from the HuggingFace mirror.
# The official 224px/64px npz on Zenodo are throttled to ~13 kB/s here, so we
# fetch the 28px originals (673 MB total) and upsample locally in prepare_data.py.
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

$dest = 'D:\test-medical\data_28'
New-Item -ItemType Directory -Force -Path $dest | Out-Null
$base = 'https://hf-mirror.com/datasets/ABCD123XYZ321/medmnist-v2/resolve/main/data'
$files = @(
  'pathmnist','dermamnist','octmnist','pneumoniamnist','chestmnist','breastmnist',
  'bloodmnist','tissuemnist','retinamnist','organamnist','organcmnist','organsmnist',
  'organmnist3d','nodulemnist3d','adrenalmnist3d','vesselmnist3d','fracturemnist3d','synapsemnist3d'
)
$sizes = @{
  'pathmnist'=205630028; 'dermamnist'=19714574; 'octmnist'=54929154; 'pneumoniamnist'=4198400;
  'chestmnist'=82850812; 'breastmnist'=542000; 'bloodmnist'=35422000; 'tissuemnist'=125000000;
  'retinamnist'=3250000; 'organamnist'=38260000; 'organcmnist'=15500000; 'organsmnist'=16550000;
  'organmnist3d'=32600000; 'nodulemnist3d'=29200000; 'adrenalmnist3d'=320000; 'vesselmnist3d'=420000;
  'fracturemnist3d'=3250000; 'synapsemnist3d'=38000000
}

$pending = @()
foreach ($f in $files) {
  $out = Join-Path $dest "$f.npz"
  if ((Test-Path $out) -and ((Get-Item $out).Length -gt 10000)) { Write-Output "skip $f"; continue }
  $pending += $f
}
Write-Output "to download: $($pending.Count)"

# 3 concurrent downloads with retries; total payload ~670 MB.
$pending | ForEach-Object -Parallel {
  $f = $_
  $out = "D:\test-medical\data_28\$f.npz"
  $url = "https://hf-mirror.com/datasets/ABCD123XYZ321/medmnist-v2/resolve/main/data/$f.npz"
  for ($attempt = 1; $attempt -le 5; $attempt++) {
    & curl.exe -L --max-time 1200 --retry 3 --retry-delay 5 -s -o $out $url
    if ((Test-Path $out) -and ((Get-Item $out).Length -gt 100000)) {
      Write-Output ("ok {0} {1:N1} MB (attempt {2})" -f $f, ((Get-Item $out).Length/1MB), $attempt)
      break
    }
    Start-Sleep -Seconds 5
  }
  if (-not ((Test-Path $out) -and ((Get-Item $out).Length -gt 100000))) { Write-Output "FAILED $f" }
} -ThrottleLimit 3

Write-Output "--- final ---"
$total = (Get-ChildItem $dest -Filter *.npz | Measure-Object Length -Sum)
Write-Output ("files={0} total={1:N1} MB" -f $total.Count, ($total.Sum/1MB))
