#!/usr/bin/env python3
"""Representation / weight-space analysis from the paper (Sec. 3, Fig. 1c).

Reports
-------
1. **Linear CKA** between the CLS features of every dataset pair, summarised as
   intra-specialist vs inter-specialist similarity.  The paper reports that
   explicit routing raises intra-group CKA for Specialist C by ~4.6x over the
   joint baseline.
2. **Weight-space cosine similarity** between the specialists' projection
   vectors (paper: A-B 0.008, A-C / B-C ~ -0.002).
3. Trainable-parameter breakdown.

    python analyze.py --checkpoint runs/mosaic_scaled/best.pt \
        --data_root D:/test-medical/data_prepared --out runs/mosaic_scaled/analysis.json
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from mosaic.config import DATASETS_EXPERT_A, DATASETS_EXPERT_B, DATASETS_EXPERT_C, get_spec
from mosaic.data import DataRegistry, epoch_batches, preprocess
from mosaic.engine import _jsonable
from mosaic.model import build_model


@torch.no_grad()
def collect_features(model, registry: DataRegistry, name: str, device,
                     batch_size: int = 64, max_samples: int = 1024) -> torch.Tensor:
    task = registry.task(name)
    gen = torch.Generator().manual_seed(0)
    batches = epoch_batches(task.num_samples("val"), batch_size, gen,
                            drop_last=False, shuffle=False)
    feats: List[torch.Tensor] = []
    total = 0
    for idx in batches:
        x_raw, _ = task.fetch("val", idx)
        x = preprocess(x_raw, task.spec, device, train=False)
        feats.append(model.backbone(x, expert_id=task.spec.expert).float().cpu())
        total += len(x)
        if total >= max_samples:
            break
    return torch.cat(feats)[:max_samples]


def linear_cka(x: torch.Tensor, y: torch.Tensor) -> float:
    """Linear centred kernel alignment between two feature matrices."""
    n = min(len(x), len(y))  # datasets may have different sample counts
    x = x[:n]
    y = y[:n]
    x = x - x.mean(0, keepdim=True)
    y = y - y.mean(0, keepdim=True)
    xty = x.T @ y
    xtx = x.T @ x
    yty = y.T @ y
    num = (xty ** 2).sum()
    den = torch.sqrt((xtx ** 2).sum() * (yty ** 2).sum())
    return float(num / den) if den > 0 else float("nan")


def weight_cosine(model) -> Dict[str, float]:
    """Cosine similarity between the specialists' effective adapter maps.

    The three specialists have different bottleneck widths (64/96/192), so their
    raw weights are not directly comparable.  We therefore compare the
    *effective* linear map of each specialist, ``M = sum_layers W_up @ W_down``
    (768x768 for every expert), which is the quantity that actually acts on the
    residual stream.  Near-zero cosine means the specialists learn independent
    transformations, as reported in the paper (Sec. 3).
    """
    adapters = [m for m in model.backbone.modules()
                if hasattr(m, "expert_a") and hasattr(m, "expert_b")]
    if not adapters:
        return {}
    eff: Dict[str, torch.Tensor] = {k: None for k in "ABC"}
    for mod in adapters:
        for tag, exp in (("A", mod.expert_a), ("B", mod.expert_b), ("C", mod.expert_c)):
            m = (exp.up.weight.detach() @ exp.down.weight.detach()).float().cpu()
            eff[tag] = m if eff[tag] is None else eff[tag] + m
    out = {}
    for a, b in itertools.combinations("ABC", 2):
        va, vb = eff[a].flatten(), eff[b].flatten()
        out[f"{a}-{b}"] = float(torch.nn.functional.cosine_similarity(
            va.unsqueeze(0), vb.unsqueeze(0)).item())
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max_samples", type=int, default=512)
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    payload = torch.load(Path(args.checkpoint), map_location="cpu", weights_only=False)
    names = payload["names"]
    model = build_model(names, payload.get("arch") or {})
    model.load_state_dict(payload["student"])
    model.to(device).eval()
    registry = DataRegistry(names, args.data_root)

    feats = {n: collect_features(model, registry, n, device, max_samples=args.max_samples)
             for n in names}

    # Order-independent pair keys: the expert groups list datasets in a different
    # order than the training list, so "A|B" and "B|A" must resolve to one entry.
    pairs = {}
    for a, b in itertools.combinations(names, 2):
        pairs[frozenset((a, b))] = linear_cka(feats[a], feats[b])

    def pair_of(a, b):
        return pairs[frozenset((a, b))]

    def group_mean(pred) -> float:
        vals = [v for k, v in pairs.items() if pred(*sorted(k))]
        return float(np.mean(vals)) if vals else float("nan")

    intra = group_mean(lambda a, b: get_spec(a).expert == get_spec(b).expert)
    inter = group_mean(lambda a, b: get_spec(a).expert != get_spec(b).expert)

    per_expert = {}
    for tag, members in (("A", DATASETS_EXPERT_A), ("B", DATASETS_EXPERT_B),
                         ("C", DATASETS_EXPERT_C)):
        sel = [n for n in members if n in names]
        vals = [pair_of(a, b) for a, b in itertools.combinations(sel, 2)]
        per_expert[tag] = float(np.mean(vals)) if vals else float("nan")

    result = {
        "checkpoint": str(args.checkpoint),
        "datasets": names,
        "cka_pairwise": {f"{sorted(k)[0]}|{sorted(k)[1]}": v for k, v in pairs.items()},
        "cka_intra_specialist": intra,
        "cka_inter_specialist": inter,
        "cka_per_specialist": per_expert,
        "weight_cosine": weight_cosine(model),
    }

    print("\n=== linear CKA (CLS features) ===")
    print(f"  intra-specialist : {intra:.4f}")
    print(f"  inter-specialist : {inter:.4f}")
    for tag, v in per_expert.items():
        print(f"  specialist {tag}     : {v:.4f}")
    print("\n=== weight-space cosine similarity (specialists) ===")
    for k, v in result["weight_cosine"].items():
        print(f"  {k}: {v:+.4f}")

    target = Path(args.out) if args.out else Path(args.checkpoint).parent / "analysis.json"
    with open(target, "w", encoding="utf-8") as f:
        json.dump(_jsonable(result), f, indent=2)
    print(f"\nsaved -> {target}")


if __name__ == "__main__":
    main()
