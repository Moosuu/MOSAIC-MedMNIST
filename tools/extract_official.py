"""Convert the **official** MedMNIST+ archives into the training layout.

Unlike ``prepare_data.py`` (which up-samples the 28px originals), this tool takes
the native 224×224 / 64³ archives and writes them out unchanged — no resampling,
so what the model sees is exactly the official data.

    # after downloading with tools/fetch_official.ps1
    python tools/extract_official.py --raw_dir D:/test-medical/data_official_raw \
        --out_dir D:/test-medical/data_official --datasets all

Accepts the standard MedMNIST filenames (``pathmnist_224.npz``,
``organmnist3d_64.npz``) as well as ``official_<name>_<size>.npz``.

Peak RAM: PathMNIST's 224 training split is ~13.5 GB of `uint8`, so keep ~16 GB free
(or convert that one dataset on its own with ``--datasets pathmnist``).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mosaic.config import ALL_DATASETS, get_spec  # noqa: E402

SPLITS = ("train", "val", "test")


def find_archive(raw: Path, name: str, size: int) -> Path | None:
    for cand in (f"{name}_{size}.npz", f"official_{name}_{size}.npz",
                 f"official_{name}.npz", f"{name}.npz"):
        p = raw / cand
        if p.is_file() and p.stat().st_size > 100_000:
            return p
    return None


def to_rgb(imgs: np.ndarray) -> np.ndarray:
    """MedMNIST stores grayscale as (N,H,W); as_rgb=True repeats it 3x."""
    if imgs.ndim == 3:
        return np.repeat(imgs[..., None], 3, axis=-1)
    if imgs.ndim == 4 and imgs.shape[-1] == 1:
        return np.repeat(imgs, 3, axis=-1)
    if imgs.ndim == 4 and imgs.shape[-1] == 3:
        return imgs
    raise RuntimeError(f"unexpected 2D shape {imgs.shape}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw_dir", required=True, help="folder holding the official *_224/_64 npz")
    ap.add_argument("--out_dir", required=True, help="destination in the prepared layout")
    ap.add_argument("--datasets", nargs="+", default=["all"],
                    help="dataset names, or 'all'")
    args = ap.parse_args()

    raw, out_root = Path(args.raw_dir), Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    names = ALL_DATASETS if args.datasets == ["all"] else args.datasets

    done, missing = [], []
    for name in names:
        spec = get_spec(name)
        size = 64 if spec.is_3d else 224
        src = find_archive(raw, spec.medmnist_name, size)
        if src is None:
            missing.append(f"{spec.medmnist_name}_{size}.npz")
            print(f"[skip] {name}: no {spec.medmnist_name}_{size}.npz in {raw}")
            continue

        out = out_root / spec.medmnist_name
        out.mkdir(parents=True, exist_ok=True)
        print(f"[{name}] {src.name}  ({src.stat().st_size / 1e9:.2f} GB)")
        npz = np.load(src)
        meta = {"name": spec.medmnist_name, "source": "official MedMNIST+",
                "size": size, "splits": {}}
        for split in SPLITS:
            imgs = npz[f"{split}_images"]
            labels = np.asarray(npz[f"{split}_labels"])
            if spec.is_3d:
                if imgs.ndim == 5 and imgs.shape[-1] == 1:
                    imgs = imgs[..., 0]
            else:
                imgs = to_rgb(imgs)
            imgs = np.ascontiguousarray(imgs)
            np.save(out / f"{split}_images.npy", imgs)
            np.save(out / f"{split}_labels.npy", labels)
            meta["splits"][split] = {"n": int(len(imgs)), "shape": list(imgs.shape[1:])}
            print(f"    {split:5s} n={len(imgs):>6d} {imgs.shape[1:]}", flush=True)
            del imgs
        with open(out / "meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        del npz
        done.append(name)

    print(f"\nconverted {len(done)}/{len(names)} datasets -> {out_root}")
    if missing:
        print("still missing: " + ", ".join(missing))


if __name__ == "__main__":
    main()
