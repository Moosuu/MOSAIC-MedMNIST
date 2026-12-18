"""Quantify how much information the 28px->target up-sampling loses.

Compares the official MedMNIST+ archive (native resolution) against the locally
reconstructed version used for training, for datasets where both exist.
"""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RAW = Path(r"D:\test-medical\data_28")
PREP = Path(r"D:\test-medical\data_prepared")
OUT = Path(r"D:\test-medical\runs")

CASES = [
    ("adrenalmnist3d", RAW / "official_adrenalmnist3d_64.npz"),
    ("vesselmnist3d", RAW / "official_vesselmnist3d_64.npz"),
    ("breastmnist", RAW / "official_breastmnist_224.npz"),
]


def highfreq_energy(x: torch.Tensor) -> float:
    """Mean absolute Laplacian response per pixel/voxel (a detail proxy)."""
    if x.dim() == 4:  # N,C,H,W  (same 2D Laplacian applied to every channel)
        c = x.shape[1]
        k2 = torch.tensor([[[[0, 1, 0], [1, -4, 1], [0, 1, 0]]]],
                          dtype=torch.float32).repeat(c, 1, 1, 1)
        return float(F.conv2d(x, k2, groups=c).abs().mean())
    k = torch.tensor([[[[0, 0, 0], [0, 1, 0], [0, 0, 0]],
                       [[0, 1, 0], [1, -6, 1], [0, 1, 0]],
                       [[0, 0, 0], [0, 1, 0], [0, 0, 0]]]], dtype=torch.float32)
    lap = F.conv3d(x, k.view(1, 1, 3, 3, 3))
    return float(lap.abs().mean())


def main():
    for name, off_path in CASES:
        if not off_path.is_file():
            print(f"{name}: official file missing, skip")
            continue
        off = np.load(off_path)
        off_img = off["train_images"]
        off_lbl = off["train_labels"]
        mine = np.load(PREP / name / "train_images.npy", mmap_mode="r")
        my_lbl = np.load(PREP / name / "train_labels.npy", mmap_mode="r")

        # raw MedMNIST archives keep grayscale 2D as (N,H,W); the training layout
        # stores it as as_rgb (N,H,W,3), so expand before comparing.
        if off_img.ndim == 3 and mine.ndim == 4:
            off_img = np.repeat(off_img[..., None], 3, axis=-1)

        print(f"\n=== {name} ===")
        print(f"official {off_img.shape} labels {off_lbl.shape} | mine {mine.shape} labels {my_lbl.shape}")

        n = min(len(off_img), len(mine))
        same_labels = np.array_equal(np.asarray(off_lbl[:n]).reshape(n, -1),
                                     np.asarray(my_lbl[:n]).reshape(n, -1))
        print(f"same sample order (labels identical): {same_labels}")

        a = torch.from_numpy(np.ascontiguousarray(off_img[:n])).float() / 255.0
        b = torch.from_numpy(np.ascontiguousarray(np.asarray(mine[:n]))).float() / 255.0
        is_3d = name.endswith("3d")  # 2D is also 4-dim as (N,H,W,C)

        mae = float((a - b).abs().mean())
        mse = float(((a - b) ** 2).mean())
        psnr = 10 * np.log10(1.0 / max(mse, 1e-12))
        # fraction of official variance explained by the reconstruction
        var_a = float(a.var())
        r2 = 1.0 - mse / max(var_a, 1e-12)

        hf_a = highfreq_energy(a.unsqueeze(1) if is_3d else a.permute(0, 3, 1, 2))
        hf_b = highfreq_energy(b.unsqueeze(1) if is_3d else b.permute(0, 3, 1, 2))

        print(f"MAE            {mae:.4f}  ({mae*255:.1f}/255 per {'voxel' if is_3d else 'pixel'})")
        print(f"PSNR           {psnr:.2f} dB")
        print(f"R^2 vs official {r2:.3f}")
        print(f"high-freq energy  official {hf_a:.5f} | mine {hf_b:.5f} "
              f"({hf_b/max(hf_a,1e-12)*100:.0f}% of official)")

        # side-by-side slice for the report
        i = 0
        if is_3d:
            mid = a.shape[1] // 2
            s_a, s_b = a[i, mid].numpy(), b[i, mid].numpy()
            label = "official 64$^3$"
        else:
            s_a = a[i].numpy()
            s_b = b[i].numpy()
            if s_a.ndim == 3:
                s_a, s_b = s_a.mean(-1), s_b.mean(-1)
            label = "official 224$^2$"
        fig, ax = plt.subplots(1, 3, figsize=(9, 3.2))
        ax[0].imshow(s_a, cmap="gray"); ax[0].set_title(label, fontsize=9)
        ax[1].imshow(s_b, cmap="gray"); ax[1].set_title("28px up-sampled", fontsize=9)
        im = ax[2].imshow(np.abs(s_a - s_b), cmap="magma")
        ax[2].set_title("|difference|", fontsize=9)
        for x in ax:
            x.axis("off")
        fig.colorbar(im, ax=ax[2], fraction=0.046)
        fig.suptitle(f"{name}: official vs reconstructed (MAE {mae*255:.1f}/255, "
                     f"high-freq {hf_b/max(hf_a,1e-12)*100:.0f}%)", fontsize=9)
        fig.tight_layout()
        out = OUT / f"resolution_gap_{name}.png"
        fig.savefig(out, dpi=150)
        print(f"saved {out}")


if __name__ == "__main__":
    main()
