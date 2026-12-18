"""Emit the official MedMNIST+ download manifest (url / size / md5) for the 18 datasets.

Sizes come from the Zenodo record metadata; MD5s come from the medmnist package
(`medmnist.INFO[...]["MD5_224"]` / `["MD5_64"]`).
"""
import csv
import json
from pathlib import Path

import medmnist
from medmnist import INFO
import urllib.request

# dataset -> size used by MOSAIC (224 for 2D, 64 for 3D)
TARGET = {
    "pathmnist": 224, "dermamnist": 224, "octmnist": 224, "pneumoniamnist": 224,
    "chestmnist": 224, "breastmnist": 224, "bloodmnist": 224, "tissuemnist": 224,
    "retinamnist": 224, "organamnist": 224, "organcmnist": 224, "organsmnist": 224,
    "organmnist3d": 64, "nodulemnist3d": 64, "adrenalmnist3d": 64,
    "vesselmnist3d": 64, "fracturemnist3d": 64, "synapsemnist3d": 64,
}

OUT = Path(r"D:\test-medical")
RECORD = "https://zenodo.org/api/records/10519652"


def remote_sizes():
    sizes = {}
    try:
        with urllib.request.urlopen(RECORD, timeout=60) as r:
            meta = json.loads(r.read().decode())
        for f in meta.get("files", []):
            sizes[f["key"]] = f["size"]
        print(f"[ok] got {len(sizes)} remote sizes from Zenodo")
    except Exception as e:  # noqa: BLE001
        print(f"[warn] could not read Zenodo metadata ({e}); sizes left blank")
    return sizes


def main():
    sizes = remote_sizes()
    rows = []
    for name, size in TARGET.items():
        info = INFO[name]
        flag = "" if size == 28 else f"_{size}"
        url = info[f"url{flag}"]
        md5 = info.get(f"MD5{flag}", "")
        fname = f"{name}{flag}.npz"
        nbytes = sizes.get(fname, 0)
        rows.append({
            "dataset": name, "size": size, "filename": fname,
            "bytes": nbytes, "mb": round(nbytes / 1e6, 1),
            "md5": md5, "url": url,
        })

    total_gb = sum(r["bytes"] for r in rows) / 1e9
    csv_path = OUT / "official_manifest.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"[ok] wrote {csv_path}")

    print(f"\ntotal: {total_gb:.1f} GB over {len(rows)} files\n")
    print("| dataset | file | size | MD5 |")
    print("|:--|:--|--:|:--|")
    for r in rows:
        print(f"| {r['dataset']} | `{r['filename']}` | {r['mb'] / 1000:.2f} GB | `{r['md5']}` |")
    print("\nURLs:")
    for r in rows:
        print(f"  {r['filename']:24s} {r['url']}")


if __name__ == "__main__":
    main()
