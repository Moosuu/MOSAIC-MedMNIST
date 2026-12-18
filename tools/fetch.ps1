# Robust resumable downloader: range-resume + stall detection + size verification.
# Usage: pwsh -File fetch.ps1 -Queue <priority|rest|weights>
param([string]$Queue = 'priority')

$ErrorActionPreference = 'Continue'
$ProgressPreference = 'SilentlyContinue'

$base  = 'https://hf-mirror.com/datasets/ABCD123XYZ321/medmnist-v2/resolve/main/data'
$wurl  = 'https://hf-mirror.com/timm/vit_base_patch16_224.augreg_in21k/resolve/main/model.safetensors'
$dataDest = 'D:\test-medical\data_28'
$wDest = 'D:\test-medical\weights\vit_base_patch16_224_in21k.safetensors'

function RemoteSize([string]$url) {
  $h = & curl.exe -sIL --max-time 60 $url 2>$null
  $len = 0
  foreach ($line in $h) {
    if ($line -match '(?i)^content-length:\s*(\d+)') {
      $v = [int64]$Matches[1]
      if ($v -gt $len) { $len = $v }
    }
  }
  return $len
}

function Fetch([string]$url, [string]$dest, [int64]$size) {
  $name = [IO.Path]::GetFileName($dest)
  if ($size -le 0) { $size = RemoteSize $url }
  Write-Output ("fetch {0} expected {1:N1}MB" -f $name, ($size/1MB))
  for ($i = 1; $i -le 80; $i++) {
    $have = 0
    if (Test-Path $dest) { $have = (Get-Item $dest).Length }
    if ($size -gt 0 -and $have -ge $size) {
      Write-Output ("done {0} {1:N1}MB" -f $name, ($have/1MB)); return $true
    }
    & curl.exe -L -C - --max-time 900 --speed-limit 15000 --speed-time 45 --retry 0 -s -o $dest $url
    Start-Sleep -Seconds 2
  }
  $final = if (Test-Path $dest) { (Get-Item $dest).Length } else { 0 }
  Write-Output ("GAVEUP {0} {1:N1}MB" -f $name, ($final/1MB))
  return $false
}

if ($Queue -eq 'weights') {
  if ((Test-Path $wDest) -and ((Get-Item $wDest).Length -gt 300MB)) { Write-Output "skip weights"; exit 0 }
  Fetch $wurl $wDest 0 | Out-Null
  exit 0
}

$priority = @('bloodmnist','organcmnist','adrenalmnist3d','vesselmnist3d','fracturemnist3d',
              'nodulemnist3d','organmnist3d','synapsemnist3d','tissuemnist')
$rest = @('pathmnist','dermamnist','octmnist','pneumoniamnist','chestmnist','breastmnist','retinamnist')

$names = if ($Queue -eq 'priority') { $priority } else { $rest }
foreach ($n in $names) {
  $dest = Join-Path $dataDest "$n.npz"
  Fetch "$base/$n.npz" $dest 0 | Out-Null
}
Write-Output "queue $Queue finished"
