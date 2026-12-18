"""MedMNIST data access + 2D/3D augmentation.

Why memory-mapped ``.npy`` files
--------------------------------
``medmnist`` stores each dataset as a compressed ``.npz`` that has to be fully
decompressed into RAM.  With 18 datasets (12 x 2D@224 RGB + 6 x 3D@64) that is
>10 GB, and on Windows every ``DataLoader`` worker would get its own copy.
``tools/prepare_data.py`` therefore converts every split once into an
*uncompressed* ``uint8`` ``.npy`` file; here we ``np.load(..., mmap_mode="r")``
them, so all workers/processes share the OS page cache and RAM stays flat.

Design notes
------------
* Batches are built by fancy-indexing the memmaps directly -- no DataLoader
  needed, which keeps the pipeline deterministic and portable on Windows.
* Augmentation is applied on the GPU *after* transferring ``uint8`` tensors
  (4x less PCIe traffic than transferring float32).
* 3D volumes use intensity-only augmentation: medical volumes have a fixed
  anatomical orientation, so spatial flips/rotations would destroy semantics.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Iterator, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .config import DatasetSpec, get_spec

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

SPLITS = ("train", "val", "test")


# ---------------------------------------------------------------------------
# Per-task storage
# ---------------------------------------------------------------------------
class TaskData:
    """Memory-mapped images/labels for one MedMNIST task."""

    def __init__(self, name: str, root: str | Path):
        self.spec: DatasetSpec = get_spec(name)
        self.name = name
        self.root = Path(root) / self.spec.medmnist_name
        if not self.root.is_dir():
            raise FileNotFoundError(
                f"Prepared data for {name} not found at {self.root}.\n"
                f"Run:  python tools/prepare_data.py --data_root {Path(root).parent}"
            )
        self._images: Dict[str, np.ndarray] = {}
        self._labels: Dict[str, np.ndarray] = {}
        for split in SPLITS:
            img_path = self.root / f"{split}_images.npy"
            lbl_path = self.root / f"{split}_labels.npy"
            if not img_path.is_file() or not lbl_path.is_file():
                raise FileNotFoundError(f"Missing {img_path.name}/{lbl_path.name} in {self.root}")
            # uint8 memmaps: shared read-only mapping, no per-worker copies.
            self._images[split] = np.load(img_path, mmap_mode="r")
            self._labels[split] = np.load(lbl_path, mmap_mode="r")

    # -- introspection ------------------------------------------------------
    def __len__(self) -> int:
        return len(self._images["train"])

    def num_samples(self, split: str) -> int:
        return len(self._images[split])

    def num_batches(self, split: str, batch_size: int, drop_last: bool = False) -> int:
        n = self.num_samples(split)
        return n // batch_size if drop_last else math.ceil(n / batch_size)

    # -- batch assembly -----------------------------------------------------
    def fetch(self, split: str, idx: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return ``(uint8 images, labels)`` for the given sample indices."""
        imgs = self._images[split][idx]
        # np memmap fancy-indexing yields a writable copy; make it contiguous.
        x = torch.from_numpy(np.ascontiguousarray(imgs))
        lbl = np.asarray(self._labels[split][idx])
        if self.spec.is_multilabel:
            y = torch.from_numpy(lbl.astype(np.float32)).reshape(len(idx), -1)
        else:
            y = torch.from_numpy(lbl.reshape(len(idx), -1)[:, 0].astype(np.int64))
        return x, y


class DataRegistry:
    """Lazily opens :class:`TaskData` objects for a set of datasets."""

    def __init__(self, names: Sequence[str], root: str | Path):
        self.root = Path(root)
        self.names = list(names)
        self._tasks: Dict[str, TaskData] = {}

    def task(self, name: str) -> TaskData:
        if name not in self._tasks:
            self._tasks[name] = TaskData(name, self.root)
        return self._tasks[name]

    def preload(self) -> "DataRegistry":
        for n in self.names:
            self.task(n)
        return self

    def summary(self) -> List[Tuple[str, str, int, int, int]]:
        rows = []
        for n in self.names:
            t = self.task(n)
            rows.append((
                n,
                "3D" if t.spec.is_3d else "2D",
                t.num_samples("train"),
                t.num_samples("val"),
                t.num_samples("test"),
            ))
        return rows


# ---------------------------------------------------------------------------
# Device-side preprocessing / augmentation
# ---------------------------------------------------------------------------
def _rotate_batch(x: torch.Tensor, degrees: torch.Tensor) -> torch.Tensor:
    """Rotate a batch of images by per-sample angles (degrees) about the centre."""
    if not bool(torch.any(degrees)):
        return x
    b = x.shape[0]
    rad = degrees.to(x.dtype) * (math.pi / 180.0)
    cos, sin = torch.cos(rad), torch.sin(rad)
    theta = torch.zeros(b, 2, 3, device=x.device, dtype=x.dtype)
    theta[:, 0, 0] = cos
    theta[:, 0, 1] = -sin
    theta[:, 1, 0] = sin
    theta[:, 1, 1] = cos
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    return F.grid_sample(x, grid, align_corners=False, padding_mode="zeros")


def _rand(shape, generator, device):
    """Uniform [0,1) sampled on CPU from ``generator`` then moved to ``device``."""
    return torch.rand(shape, generator=generator).to(device)


def preprocess(
    x: torch.Tensor,
    spec: DatasetSpec,
    device: torch.device,
    train: bool = False,
    generator: torch.Generator | None = None,
    rotation_degrees: float = 15.0,
    flip_prob: float = 0.5,
    intensity_prob: float = 0.5,
) -> torch.Tensor:
    """uint8 NHWC (2D) / NDHW (3D) -> normalised float tensor on ``device``."""
    if spec.is_3d:
        x = x.unsqueeze(1)  # N,1,D,H,W
    else:
        x = x.permute(0, 3, 1, 2)  # N,C,H,W
    x = x.to(device, non_blocking=True).float().div_(255.0)

    if spec.is_3d:
        # Intensity-only augmentation (no spatial transforms on volumes).
        if train and intensity_prob > 0:
            b = x.shape[0]
            do = _rand((b,), generator, device) < intensity_prob
            if bool(do.any()):
                shift = _rand((b, 1, 1, 1, 1), generator, device) * 0.2 - 0.1
                scale = 0.9 + _rand((b, 1, 1, 1, 1), generator, device) * 0.2
                aug = (x * scale + shift).clamp_(0.0, 1.0)
                x = torch.where(do.view(b, 1, 1, 1, 1), aug, x)
        return x

    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    x = (x - mean) / std

    if train:
        b = x.shape[0]
        if flip_prob > 0:
            flip = _rand((b,), generator, device) < flip_prob
            if bool(flip.any()):
                x = x.clone()
                x[flip] = torch.flip(x[flip], dims=[3])
        if rotation_degrees > 0:
            rot_mask = _rand((b,), generator, device) < flip_prob
            degrees = (_rand((b,), generator, device) * 2 - 1) * rotation_degrees
            degrees = torch.where(rot_mask, degrees, torch.zeros_like(degrees))
            if bool(torch.any(degrees)):
                x = _rotate_batch(x, degrees)
    return x


# ---------------------------------------------------------------------------
# Batch iteration
# ---------------------------------------------------------------------------
def epoch_batches(
    n_samples: int,
    batch_size: int,
    generator: torch.Generator,
    drop_last: bool = True,
    shuffle: bool = True,
) -> List[np.ndarray]:
    """Split one epoch into batches of sample indices."""
    if shuffle:
        perm = torch.randperm(n_samples, generator=generator).numpy()
    else:
        perm = np.arange(n_samples)
    n_batches = n_samples // batch_size if drop_last else math.ceil(n_samples / batch_size)
    return [perm[i * batch_size:(i + 1) * batch_size] for i in range(n_batches)]


def iter_loader(
    task: TaskData,
    split: str,
    batch_size: int,
    device: torch.device,
    generator: torch.Generator | None = None,
    train: bool = False,
    drop_last: bool = True,
    shuffle: bool = True,
    max_batches: int | None = None,
    aug: dict | None = None,
) -> Iterator[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Yield ``(x, y, raw_uint8_x)`` batches for one epoch.

    ``raw_uint8_x`` is the un-augmented CPU tensor, used by the teacher branch
    and by the evaluation code.
    """
    gen = generator if generator is not None else torch.Generator().manual_seed(0)
    batches = epoch_batches(task.num_samples(split), batch_size, gen,
                            drop_last=drop_last and split == "train", shuffle=shuffle)
    if max_batches is not None:
        batches = batches[:max_batches]
    knobs = aug or {}
    for idx in batches:
        x_raw, y = task.fetch(split, idx)
        x = preprocess(x_raw, task.spec, device, train=train, generator=gen, **knobs)
        yield x, y.to(device, non_blocking=True), x_raw
