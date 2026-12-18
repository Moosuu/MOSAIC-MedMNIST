"""Generate a tiny synthetic dataset in the ``prepared`` layout for smoke tests.

    python tools/make_dummy_data.py --out_dir D:/test-medical/data_dummy

Creates BloodMNIST / BreastMNIST (2D, 224) and AdrenalMNIST3D (3D, 64) with a
handful of samples so the full train/eval/analysis path can be exercised without
touching the real MedMNIST download.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

SPECS = {
    "bloodmnist": dict(n=48, shape=(224, 224, 3), classes=8, is_3d=False),
    "breastmnist": dict(n=32, shape=(224, 224, 3), classes=2, is_3d=False),
    "adrenalmnist3d": dict(n=24, shape=(64, 64, 64), classes=2, is_3d=True),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default=str(Path(__file__).resolve().parents[2] / "data_dummy"))
    args = ap.parse_args()
    root = Path(args.out_dir)
    rng = np.random.default_rng(0)

    for name, spec in SPECS.items():
        d = root / name
        d.mkdir(parents=True, exist_ok=True)
        for split, frac in (("train", 1.0), ("val", 0.5), ("test", 0.5)):
            n = max(2, int(spec["n"] * frac))
            labels = rng.integers(0, spec["classes"], size=(n, 1)).astype(np.int64)
            # Class-conditional mean shift so the task is learnable.
            base = rng.normal(0, 40, size=(1,) + spec["shape"])
            imgs = np.empty((n,) + spec["shape"], dtype=np.uint8)
            for i in range(n):
                noise = rng.normal(0, 25, size=spec["shape"])
                arr = base + labels[i, 0] * 12 + noise
                imgs[i] = np.clip(arr, 0, 255).astype(np.uint8)
            np.save(d / f"{split}_images.npy", imgs)
            np.save(d / f"{split}_labels.npy", labels)
        print(f"{name}: {spec['shape']} classes={spec['classes']} -> {d}")
    print("done")


if __name__ == "__main__":
    main()
