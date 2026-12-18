"""Build the memory-mapped training tensors from the MedMNIST ``.npz`` files.

MedMNIST ships ``{name}.npz`` (28px originals) plus up-sampled variants
``{name}_64/_128/_224.npz``.  Those up-sampled archives are 29 GB in total and
are hosted only on Zenodo, which is badly throttled on many networks.  This
script therefore takes the 28px originals and reproduces the official up-sampling
locally (bicubic for 2D, trilinear for 3D) using GPU/CPU ``torch`` interpolation.

Output (``<out_dir>``, default ``<data_root>/prepared``)::

    prepared/<name>/train_images.npy   uint8 (N,H,W,C) 2D or (N,D,H,W) 3D
    prepared/<name>/train_labels.npy
    prepared/<name>/{val,test}_images.npy ...
    prepared/<name>/meta.json

Usage::

    python tools/prepare_data.py --raw_dir D:/test-medical/data_28 \
        --out_dir D:/test-medical/data_prepared --size_2d 224 --size_3d 64
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

SPLITS = ("train", "val", "test")

DATASETS = [
    "pathmnist", "dermamnist", "octmnist", "pneumoniamnist", "chestmnist",
    "breastmnist", "bloodmnist", "tissuemnist", "retinamnist",
    "organamnist", "organcmnist", "organsmnist",
    "organmnist3d", "nodulemnist3d", "adrenalmnist3d", "vesselmnist3d",
    "fracturemnist3d", "synapsemnist3d",
]


def resize_2d(imgs: np.ndarray, size: int, device: str, chunk: int = 4096) -> np.ndarray:
    """(N,H,W,C) uint8 -> (N,size,size,C) uint8 via bicubic interpolation."""
    n = len(imgs)
    if imgs.shape[1] == size and imgs.shape[2] == size:
        return imgs
    out = np.empty((n, size, size, imgs.shape[3]), dtype=np.uint8)
    for start in range(0, n, chunk):
        block = torch.from_numpy(np.ascontiguousarray(imgs[start:start + chunk]))
        block = block.permute(0, 3, 1, 2).to(device, non_blocking=True).float()
        block = F.interpolate(block, size=(size, size), mode="bicubic",
                              align_corners=False, antialias=False)
        block = block.clamp_(0, 255).round_().to(torch.uint8).cpu()
        out[start:start + chunk] = block.permute(0, 2, 3, 1).numpy()
    return out


def resize_3d(vols: np.ndarray, size: int, device: str, chunk: int = 128) -> np.ndarray:
    """(N,D,H,W) uint8 -> (N,size,size,size) uint8 via trilinear interpolation."""
    n = len(vols)
    if vols.shape[1] == size:
        return vols
    out = np.empty((n, size, size, size), dtype=np.uint8)
    for start in range(0, n, chunk):
        block = torch.from_numpy(np.ascontiguousarray(vols[start:start + chunk]))
        block = block.unsqueeze(1).to(device, non_blocking=True).float()
        block = F.interpolate(block, size=(size, size, size), mode="trilinear",
                              align_corners=False)
        block = block.clamp_(0, 255).round_().to(torch.uint8).cpu()
        out[start:start + chunk] = block.squeeze(1).numpy()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw_dir", required=True, help="directory with {name}.npz (28px)")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--size_2d", type=int, default=224)
    ap.add_argument("--size_3d", type=int, default=64)
    ap.add_argument("--datasets", nargs="+", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    raw = Path(args.raw_dir)
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    names = args.datasets or DATASETS
    print(f"raw={raw}\nout={out_root}\n2D->{args.size_2d} 3D->{args.size_3d} device={args.device}")

    for i, name in enumerate(names, 1):
        src = raw / f"{name}.npz"
        if not src.is_file():
            print(f"[{i}/{len(names)}] {name}: missing {src}, skipping")
            continue
        is_3d = name.endswith("3d")
        target = args.size_3d if is_3d else args.size_2d
        out_dir = out_root / name
        out_dir.mkdir(parents=True, exist_ok=True)
        npz = np.load(src)
        meta = {"name": name, "is_3d": is_3d, "target_size": target,
                "source_size": 28, "splits": {}}
        print(f"[{i}/{len(names)}] {name} ({'3D' if is_3d else '2D'}) -> {target}px", flush=True)
        for split in SPLITS:
            imgs = npz[f"{split}_images"]
            labels = np.asarray(npz[f"{split}_labels"])
            if is_3d:
                if imgs.ndim == 5 and imgs.shape[-1] == 1:
                    imgs = imgs[..., 0]
            else:
                # MedMNIST stores grayscale as (N,H,W); as_rgb=True repeats it 3x.
                if imgs.ndim == 3:
                    imgs = np.repeat(imgs[..., None], 3, axis=-1)
                elif imgs.ndim == 4 and imgs.shape[-1] == 1:
                    imgs = np.repeat(imgs, 3, axis=-1)
                elif imgs.ndim != 4 or imgs.shape[-1] != 3:
                    raise RuntimeError(f"{name}/{split}: unexpected shape {imgs.shape}")
            imgs = resize_3d(imgs, target, args.device) if is_3d \
                else resize_2d(imgs, target, args.device)
            np.save(out_dir / f"{split}_images.npy", imgs)
            np.save(out_dir / f"{split}_labels.npy", labels)
            meta["splits"][split] = {"n": int(len(imgs)), "shape": list(imgs.shape[1:]),
                                     "labels": list(labels.shape[1:])}
            print(f"    {split:5s} n={len(imgs):>6d} {imgs.shape[1:]} labels={labels.shape[1:]}",
                  flush=True)
        with open(out_dir / "meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
    print("done")


if __name__ == "__main__":
    main()
