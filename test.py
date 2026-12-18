#!/usr/bin/env python3
"""Evaluate a MOSAIC checkpoint on the val/test splits.

    python test.py --checkpoint runs/mosaic_scaled/best.pt \
        --data_root D:/test-medical/data_prepared --split test
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from mosaic.data import DataRegistry
from mosaic.engine import _jsonable, evaluate_datasets, format_table
from mosaic.model import build_model


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--which", default="student", choices=["student", "teacher", "both"])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    payload = torch.load(Path(args.checkpoint), map_location="cpu", weights_only=False)
    names = payload["names"]
    arch = payload.get("arch") or {}
    print(f"checkpoint round={payload.get('round')} best_val_acc={payload.get('best_acc')}")
    print(f"datasets: {names}")

    model = build_model(names, arch)
    model.load_state_dict(payload["student"])
    model.to(device).eval()

    registry = DataRegistry(names, args.data_root)
    out = {}
    if args.which in ("student", "both"):
        student = evaluate_datasets(model, registry, names, args.split, device, args.batch_size)
        print(format_table(student, names, f"=== {args.split} / student ==="))
        out["student"] = student
    if args.which in ("teacher", "both") and "teacher" in payload:
        from mosaic.model import EMAModel
        teacher = EMAModel(model)
        teacher.module.load_state_dict(payload["teacher"])
        teacher.to(device).eval()
        tres = evaluate_datasets(teacher, registry, names, args.split, device, args.batch_size)
        print(format_table(tres, names, f"=== {args.split} / teacher ==="))
        out["teacher"] = tres

    target = Path(args.out) if args.out else Path(args.checkpoint).parent / f"{args.split}_results.json"
    with open(target, "w", encoding="utf-8") as f:
        json.dump(_jsonable(out), f, indent=2)
    print(f"saved -> {target}")


if __name__ == "__main__":
    main()
