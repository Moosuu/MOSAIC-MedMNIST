# Segmented, resumable downloader for the official MedMNIST+ (224 / 64) archives.
#
# Why this is not a one-liner:
#   * Zenodo throttles each TCP connection to ~30 kB/s, but the limit is per
#     connection -- 8-12 parallel range requests reach ~130-155 kB/s.
#   * Zenodo intermittently answers with a ~16.6 kB HTML error page instead of
#     the file (rate limiting). A naive downloader writes that page to disk and
#     reports "1 % downloaded".
#   * The Zenodo API's `size` field is stale for some files (vesselmnist3d_64 is
#     2,653,988 bytes on the wire but 2,527,797 in the API), so sizes are taken
#     from the server's Content-Range/Content-Length at run time.
#   * The medmnist package's MD5 is authoritative: a file is accepted only when
#     its MD5 matches.
#
#   pwsh -File tools/fetch_official.ps1 -Set small      # 60 MB (3D small + breast)
#   pwsh -File tools/fetch_official.ps1 -Set 3d         # 1.1 GB (all six 3D)
#   pwsh -File tools/fetch_official.ps1 -Set scaled     # 2.9 GB (8-dataset subset)
#   pwsh -File tools/fetch_official.ps1 -Set all        # 31 GB
#
# Safe to Ctrl-C and re-run: finished segments are reused.
param(
  [string]$Dest = "D:\test-medical\data_official_raw",
  [ValidateSet('small', '3d', 'scaled', 'all', 'none')]
  [string]$Set = "small",
  [string[]]$Names = @(),
  [int]$Connections = 10,
  [int]$SegmentMB = 8
)

$ErrorActionPreference = 'Continue'
$ProgressPreference = 'SilentlyContinue'
New-Item -ItemType Directory -Force -Path $Dest | Out-Null

# filename -> MD5 (from medmnist.INFO, i.e. what the library itself verifies)
$MD5 = @{
  'adrenalmnist3d_64.npz'  = '17721accfe9fb005146a47d33bc54b2f'
  'vesselmnist3d_64.npz'   = '6bb274a8846e1097066dcd64e2c4520f'
  'fracturemnist3d_64.npz' = 'f01d7e6316aedf4210da0da5b7437b42'
  'breastmnist_224.npz'    = 'b56378a6eefa9fed602bb16d192d4c8b'
  'retinamnist_224.npz'    = 'eae7e3b6f3fcbda4ae613ebdcbe35348'
  'pneumoniamnist_224.npz' = 'd6a3c71de1b945ea11211b03746c1fe1'
  'nodulemnist3d_64.npz'   = 'c47c5b7d457bf6332200d2ea6d64ecd8'
  'organmnist3d_64.npz'    = '58a2205adf14a9d0a189cb06dc78bf10'
  'synapsemnist3d_64.npz'  = '43bd14ebf3af9d3dd072446fedc14d5e'
  'organcmnist_224.npz'    = '050f5e875dc056f6768abf94ec9995d1'
  'organsmnist_224.npz'    = 'b354719e553fbbb2513d5533f52a4cb1'
  'dermamnist_224.npz'     = '8974907d8e169bef5f5b96bc506ae45d'
  'bloodmnist_224.npz'     = 'b718ff6835fcbdb22ba9eacccd7b2601'
  'organamnist_224.npz'    = '50747347e05c87dd3aaf92c49f9f3170'
  'tissuemnist_224.npz'    = 'b077128c4a949f0a4eb01517f9037b9c'
  'chestmnist_224.npz'     = '45bd33e6f06c3e8cdb481c74a89152aa'
  'octmnist_224.npz'       = 'abc493b6d529d5de7569faaef2773ba3'
  'pathmnist_224.npz'      = '2c51a510bcdc9cf8ddb2af93af1eadec'
}

$sets = @{
  small  = @('adrenalmnist3d_64','vesselmnist3d_64','fracturemnist3d_64','breastmnist_224')
  '3d'   = @('adrenalmnist3d_64','vesselmnist3d_64','fracturemnist3d_64',
             'nodulemnist3d_64','organmnist3d_64','synapsemnist3d_64')
  scaled = @('adrenalmnist3d_64','vesselmnist3d_64','fracturemnist3d_64','breastmnist_224',
             'retinamnist_224','pneumoniamnist_224','dermamnist_224','bloodmnist_224')
  all    = @('adrenalmnist3d_64','vesselmnist3d_64','fracturemnist3d_64','breastmnist_224',
             'retinamnist_224','pneumoniamnist_224','nodulemnist3d_64','organmnist3d_64',
             'synapsemnist3d_64','organcmnist_224','organsmnist_224','dermamnist_224',
             'bloodmnist_224','organamnist_224','tissuemnist_224','chestmnist_224',
             'octmnist_224','pathmnist_224')
}

if ($Names.Count -gt 0) { $queue = $Names } else { $queue = $sets[$Set] }
$queue = @($queue | ForEach-Object { if ($_ -like '*.npz') { $_ } else { "$_.npz" } })
if ($queue.Count -eq 0) { Write-Host "nothing to do"; return }

function Get-RemoteSize([string]$url) {
  # Content-Range carries the true total; fall back to Content-Length.
  for ($i = 1; $i -le 8; $i++) {
    $h = & curl.exe -sS -L -r 0-0 -D - -o NUL --max-time 40 $url 2>$null
    $m = $h | Select-String -Pattern 'content-range:\s*bytes\s+\d+-\d+/(\d+)'
    if ($m) { return [int64]$m.Matches[0].Groups[1].Value }
    $m = $h | Select-String -Pattern '^content-length:\s*(\d+)'
    if ($m) {
      $v = [int64]$m.Matches[0].Groups[1].Value
      if ($v -gt 100000) { return $v }
    }
    Start-Sleep -Seconds (5 * $i)
  }
  return 0
}

Write-Host ("queue: {0} files -> {1}" -f $queue.Count, $Dest) -ForegroundColor Cyan

foreach ($file in $queue) {
  if (-not $MD5.ContainsKey($file)) { Write-Host "unknown $file" -ForegroundColor Yellow; continue }
  $want = $MD5[$file]
  $path = Join-Path $Dest $file
  $url = "https://zenodo.org/records/10519652/files/$file`?download=1"

  if (Test-Path $path) {
    if ((Get-FileHash $path -Algorithm MD5).Hash.ToLower() -eq $want) {
      Write-Host "skip $file (md5 ok)" -ForegroundColor Green; continue
    }
    Write-Host "removing bad $file" -ForegroundColor Yellow
    Remove-Item $path -Force
  }
  Get-ChildItem "$path.part*" -ErrorAction SilentlyContinue |
    Remove-Item -Force -ErrorAction SilentlyContinue

  $size = Get-RemoteSize $url
  if ($size -le 0) {
    Write-Host "could not determine size of $file (rate limited?) -- retry later" -ForegroundColor Red
    continue
  }
  Write-Host ("`n>>> {0}  {1:N2} MB" -f $file, ($size / 1MB)) -ForegroundColor Cyan
  $sw = [Diagnostics.Stopwatch]::StartNew()

  $segLen = [int64]($SegmentMB * 1MB)
  $nSeg = [int][Math]::Ceiling($size / $segLen)
  if ($nSeg -lt 1) { $nSeg = 1 }
  if ($nSeg -gt $Connections) { $nSeg = $Connections }
  $segLen = [int64][Math]::Ceiling($size / $nSeg)
  $segInfo = 1..$nSeg | ForEach-Object {
    $s = [int64](($_ - 1) * $segLen)
    $e = [int64][Math]::Min($s + $segLen - 1, $size - 1)
    [pscustomobject]@{ Index = $_; Start = $s; End = $e; Len = [int64]($e - $s + 1) }
  }

  $segInfo | ForEach-Object -Parallel {
    $seg = $_
    $part = "$using:path.part$($seg.Index)"
    if ((Test-Path $part) -and (Get-Item $part).Length -eq $seg.Len) { return }
    Remove-Item $part -Force -ErrorAction SilentlyContinue
    $stalls = 0
    while ($true) {
      $have = if (Test-Path $part) { (Get-Item $part).Length } else { 0 }
      if ($have -ge $seg.Len) { break }
      if ($stalls -ge 30) { Write-Host "  seg$($seg.Index): giving up"; break }
      $rs = $seg.Start + $have
      $tmp = "$part.tmp"
      $hdr = "$part.hdr"
      Remove-Item $tmp, $hdr -ErrorAction SilentlyContinue
      & curl.exe -sS -L -r "$rs-$($seg.End)" -D $hdr --connect-timeout 20 --max-time 600 -o $tmp $using:url 2>$null
      $got = if (Test-Path $tmp) { (Get-Item $tmp).Length } else { 0 }
      # The server must answer 206 with Content-Range starting exactly at $rs.
      # Some CDN responses ignore the Range header and send the whole file (200);
      # appending that at $rs would splice the wrong bytes and silently corrupt the
      # file (this is what broke organamnist_224 on the first attempt).
      $rangeOk = $false
      if (Test-Path $hdr) {
        $h = Get-Content $hdr -Raw
        if ($h -match "(?i)content-range:\s*bytes\s+$rs-") { $rangeOk = $true }
      }
      if (-not $rangeOk -or $got -le 0 -or $got -gt ($seg.Len - $have)) {
        $got = 0
      } elseif ($got -lt 200000) {
        $head = [IO.File]::ReadAllBytes($tmp)
        if ($head.Length -gt 0 -and $head[0] -eq 0x3C) { $got = 0 }   # '<' => HTML error page
      }
      if ($got -gt 0) {
        $stalls = 0
        $fs = [IO.File]::Open($part, [IO.FileMode]::Append, [IO.FileAccess]::Write)
        try {
          $ins = [IO.File]::OpenRead($tmp)
          try { $ins.CopyTo($fs) } finally { $ins.Dispose() }
        } finally { $fs.Dispose() }
      } else {
        $stalls++
        Remove-Item $tmp, $hdr -ErrorAction SilentlyContinue
        Start-Sleep -Seconds ([Math]::Min(3 * $stalls, 30))
        continue
      }
      Remove-Item $tmp, $hdr -ErrorAction SilentlyContinue
    }
    if ((Test-Path $part) -and (Get-Item $part).Length -gt $seg.Len) {
      $fs = [IO.File]::Open($part, [IO.FileMode]::Open, [IO.FileAccess]::ReadWrite)
      try { $fs.SetLength($seg.Len) } finally { $fs.Dispose() }
    }
  } -ThrottleLimit $Connections

  $bad = @()
  foreach ($seg in $segInfo) {
    $p = "$path.part$($seg.Index)"
    $len = if (Test-Path $p) { (Get-Item $p).Length } else { 0 }
    if ($len -ne $seg.Len) { $bad += "s$($seg.Index)=$len/$($seg.Len)" }
  }
  if ($bad.Count -gt 0) {
    Write-Host ("INCOMPLETE {0} [{1}] -- re-run to resume" -f $file, ($bad -join ' ')) -ForegroundColor Yellow
    continue
  }

  $out = [IO.File]::Open($path, [IO.FileMode]::Create, [IO.FileAccess]::Write)
  try {
    foreach ($seg in $segInfo) {
      $p = "$path.part$($seg.Index)"
      $ins = [IO.File]::OpenRead($p)
      try { $ins.CopyTo($out) } finally { $ins.Dispose() }
    }
  } finally { $out.Dispose() }

  $hash = (Get-FileHash $path -Algorithm MD5).Hash.ToLower()
  if ($hash -ne $want) {
    Write-Host "MD5 MISMATCH $file ($hash) -- discarding, re-run to retry" -ForegroundColor Red
    Remove-Item $path -Force
    Get-ChildItem "$path.part*" -ErrorAction SilentlyContinue |
      Remove-Item -Force -ErrorAction SilentlyContinue
    continue
  }
  Get-ChildItem "$path.part*" -ErrorAction SilentlyContinue |
    Remove-Item -Force -ErrorAction SilentlyContinue
  $sw.Stop()
  Write-Host ("DONE {0}  {1:N2} MB in {2:N1} min ({3:N1} kB/s)" -f `
      $file, ($size / 1MB), $sw.Elapsed.TotalMinutes, ($size / 1KB / $sw.Elapsed.TotalSeconds)) -ForegroundColor Green
}

Write-Host "`n--- summary ---" -ForegroundColor Cyan
Get-ChildItem $Dest -Filter *.npz | Sort-Object Name |
  Select-Object Name, @{n = 'MB'; e = { [math]::Round($_.Length / 1MB, 1) } } | Format-Table -AutoSize
