"""Sanity check that every prepared dataset opens and the 18-head model builds.

    python tools/check_full_setup.py --data_root ../data_official
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mosaic.config import ALL_DATASETS
from mosaic.data import DataRegistry
from mosaic.model import build_model, count_parameters


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default=str(Path(__file__).resolve().parents[2] / "data_official"))
    args = ap.parse_args()

    reg = DataRegistry(ALL_DATASETS, args.data_root).preload()
    rows = reg.summary()
    print("dataset          kind   train    val   test")
    for name, kind, a, b, c in rows:
        print(f"{name:16s} {kind:4s} {a:7d} {b:6d} {c:6d}")
    print(f"\ndatasets: {len(rows)}  train samples / round: {sum(r[2] for r in rows)}")

    model = build_model(ALL_DATASETS)
    model.freeze_backbone()
    total, trainable = count_parameters(model)
    print(f"trainable {trainable/1e6:.3f}M / total {total/1e6:.2f}M = {100*trainable/total:.1f}%")
    print(f"heads {model.param_report()['heads']/1e6:.3f}M")
    for key, val in sorted(model.param_report().items()):
        if key != "TOTAL":
            print(f"  {key:14s} {val/1e6:7.3f}M")
    return 0


if __name__ == "__main__":
    sys.exit(main())
