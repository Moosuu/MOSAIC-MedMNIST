#!/usr/bin/env python3
"""Cross-platform downloader for the official MedMNIST+ (224 / 64) archives.

Works on Linux / macOS / Windows with only the standard library.

Why not plain ``curl``/``wget``: Zenodo throttles *each TCP connection* to
~30 kB/s but not the total, so this downloads every file as N byte ranges in
parallel (10 connections ~= 150 kB/s), detects the ~16 kB HTML error pages that
rate limiting returns, resumes finished ranges, and only accepts a file whose
MD5 matches the value shipped with the ``medmnist`` package.

    python tools/fetch_official.py --dest ../data_official_raw --set all
    python tools/fetch_official.py --dest ../data_official_raw --names pathmnist_224.npz
    python tools/fetch_official.py --dest ../data_official_raw --verify-only
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE = "https://zenodo.org/records/10519652/files/{name}?download=1"

MD5 = {
    "adrenalmnist3d_64.npz": "17721accfe9fb005146a47d33bc54b2f",
    "vesselmnist3d_64.npz": "6bb274a8846e1097066dcd64e2c4520f",
    "fracturemnist3d_64.npz": "f01d7e6316aedf4210da0da5b7437b42",
    "breastmnist_224.npz": "b56378a6eefa9fed602bb16d192d4c8b",
    "retinamnist_224.npz": "eae7e3b6f3fcbda4ae613ebdcbe35348",
    "pneumoniamnist_224.npz": "d6a3c71de1b945ea11211b03746c1fe1",
    "nodulemnist3d_64.npz": "c47c5b7d457bf6332200d2ea6d64ecd8",
    "organmnist3d_64.npz": "58a2205adf14a9d0a189cb06dc78bf10",
    "synapsemnist3d_64.npz": "43bd14ebf3af9d3dd072446fedc14d5e",
    "organcmnist_224.npz": "050f5e875dc056f6768abf94ec9995d1",
    "organsmnist_224.npz": "b354719e553fbbb2513d5533f52a4cb1",
    "dermamnist_224.npz": "8974907d8e169bef5f5b96bc506ae45d",
    "bloodmnist_224.npz": "b718ff6835fcbdb22ba9eacccd7b2601",
    "organamnist_224.npz": "50747347e05c87dd3aaf92c49f9f3170",
    "tissuemnist_224.npz": "b077128c4a949f0a4eb01517f9037b9c",
    "chestmnist_224.npz": "45bd33e6f06c3e8cdb481c74a89152aa",
    "octmnist_224.npz": "abc493b6d529d5de7569faaef2773ba3",
    "pathmnist_224.npz": "2c51a510bcdc9cf8ddb2af93af1eadec",
}

SETS = {
    "small": ["adrenalmnist3d_64", "vesselmnist3d_64", "fracturemnist3d_64", "breastmnist_224"],
    "3d": ["adrenalmnist3d_64", "vesselmnist3d_64", "fracturemnist3d_64",
           "nodulemnist3d_64", "organmnist3d_64", "synapsemnist3d_64"],
    "scaled": ["adrenalmnist3d_64", "vesselmnist3d_64", "fracturemnist3d_64", "breastmnist_224",
               "retinamnist_224", "pneumoniamnist_224", "dermamnist_224", "bloodmnist_224"],
    "all": list(MD5),
}

_print_lock = threading.Lock()


def log(msg: str) -> None:
    with _print_lock:
        print(msg, flush=True)


def md5_of(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def remote_size(url: str, tries: int = 8) -> int:
    """True size from Content-Range (falls back to Content-Length)."""
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
            with urllib.request.urlopen(req, timeout=40) as r:
                cr = r.headers.get("Content-Range")
                if cr and "/" in cr:
                    return int(cr.rsplit("/", 1)[1])
                cl = r.headers.get("Content-Length")
                if cl and int(cl) > 100_000:
                    return int(cl)
        except Exception:
            pass
        time.sleep(min(5 * (i + 1), 30))
    return 0


def fetch_range(url: str, part: Path, start: int, end: int, max_tries: int = 30) -> bool:
    """Download [start, end] into *part*, resuming on failure."""
    want = end - start + 1
    stalls = 0
    while True:
        have = os.path.getsize(part) if os.path.exists(part) else 0
        if have >= want:
            return True
        if stalls >= max_tries:
            return False
        rs = start + have
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={rs}-{end}"})
            with urllib.request.urlopen(req, timeout=90) as r:
                if r.status != 206:
                    raise RuntimeError(f"status {r.status} (expected 206)")
                cr = r.headers.get("Content-Range", "")
                if not cr.startswith(f"bytes {rs}-"):
                    raise RuntimeError(f"bad Content-Range {cr!r}")
                first = True
                with open(part, "ab") as f:
                    while True:
                        chunk = r.read(1 << 20)
                        if not chunk:
                            break
                        if first and chunk[:1] == b"<":
                            raise RuntimeError("HTML error page")
                        first = False
                        f.write(chunk)
            if os.path.exists(part) and os.path.getsize(part) > want:
                os.truncate(part, want)
            stalls = 0
        except Exception as e:  # noqa: BLE001
            stalls += 1
            got = os.path.getsize(part) if os.path.exists(part) else 0
            if got > have:
                stalls = 0
            else:
                time.sleep(min(3 * stalls, 30))
            if stalls % 5 == 0:
                log(f"    {part.name}: {e} (retry {stalls})")
    return False


def download(url: str, dest: Path, connections: int, segment_mb: int) -> bool:
    size = remote_size(url)
    if size <= 0:
        log(f"  ! could not read remote size for {dest.name} (rate limited?)")
        return False
    seg_len = segment_mb * 1000 * 1000
    n = max(1, min(connections, (size + seg_len - 1) // seg_len))
    bounds = []
    for i in range(n):
        s = i * size // n
        e = (i + 1) * size // n - 1
        bounds.append((i, s, e))
    log(f"  {size/1e6:.1f} MB, {n} segments")
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=n) as ex:
        futs = [ex.submit(fetch_range, url, Path(f"{dest}.part{i}"), s, e) for i, s, e in bounds]
        ok = all(f.result() for f in futs)
    if not ok:
        return False
    with open(dest, "wb") as out:
        for i, _, _ in bounds:
            p = Path(f"{dest}.part{i}")
            with open(p, "rb") as f:
                while True:
                    b = f.read(8 << 20)
                    if not b:
                        break
                    out.write(b)
            p.unlink()
    log(f"  done in {(time.time()-t0)/60:.1f} min")
    return True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", default="../data_official_raw")
    ap.add_argument("--set", default="all", choices=sorted(SETS))
    ap.add_argument("--names", nargs="+", default=None)
    ap.add_argument("--connections", type=int, default=10)
    ap.add_argument("--segment-mb", type=int, default=8)
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()

    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)
    names = args.names if args.names else SETS[args.set]
    names = [n if n.endswith(".npz") else n + ".npz" for n in names]

    bad, missing = [], []
    for name in names:
        if name not in MD5:
            log(f"unknown file {name}")
            continue
        p = dest / name
        if p.exists() and md5_of(p) == MD5[name]:
            log(f"ok   {name}")
            continue
        if args.verify_only:
            (bad if p.exists() else missing).append(name)
            continue
        if p.exists():
            log(f"removing bad {name}")
            p.unlink()
        log(f"fetch {name}")
        if download(BASE.format(name=name), p, args.connections, args.segment_mb) \
                and md5_of(p) == MD5[name]:
            log(f"DONE {name}")
        else:
            bad.append(name)
    if missing:
        log("missing: " + ", ".join(missing))
    if bad:
        log("bad: " + ", ".join(bad))
    return 1 if (bad or missing) else 0


if __name__ == "__main__":
    sys.exit(main())
