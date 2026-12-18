"""Build the comparison figure for the scaled MOSAIC experiments.

Usage:
    python tools/make_figure.py --out runs/comparison.png \
        --run "MOSAIC=runs/mosaic_w1_seed42" --run "Joint=runs/joint_w1_seed42" \
        --run "Single=runs/single_seed42"
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

COLORS = {"MOSAIC": "#1b6ca8", "MOSAIC (warmup=5)": "#7fb3d5",
          "Joint": "#e07b39", "Single": "#6a6a6a"}


def load(run_dir: Path):
    p = run_dir / "summary.json"
    if not p.is_file():
        return None
    d = json.loads(p.read_text(encoding="utf-8"))
    t = d.get("test", d)
    if "per_task" in t:
        return {"per_task": t["per_task"], "agg": t,
                "trainable": d.get("trainable")}
    return {"per_task": d.get("per_task"), "agg": d, "trainable": d.get("trainable")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", default=[],
                    help='label=runs/<dir>  (repeatable)')
    ap.add_argument("--out", default="runs/comparison.png")
    ap.add_argument("--title", default="Scaled MOSAIC experiment (8 datasets, ViT-B/16 frozen)")
    args = ap.parse_args()

    series = {}
    for spec in args.run:
        label, path = spec.split("=", 1)
        s = load(Path(path))
        if s and s["per_task"]:
            series[label] = s
    if not series:
        raise SystemExit("no run summaries found")

    names = list(next(iter(series.values()))["per_task"])
    methods = list(series)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), gridspec_kw={"width_ratios": [2.1, 1]})

    ax = axes[0]
    w = 0.8 / len(methods)
    x = np.arange(len(names))
    for i, m in enumerate(methods):
        vals = [series[m]["per_task"][n]["acc"] * 100 for n in names]
        ax.bar(x + i * w - (len(methods) - 1) * w / 2, vals, w, label=m,
               color=COLORS.get(m, None))
    ax.set_xticks(x)
    ax.set_xticklabels([n.replace("MNIST", "") + ("\n(3D)" if n.endswith("3D") else "\n(2D)")
                        for n in names], rotation=30, ha="right", fontsize=7.5)
    ax.set_ylabel("test accuracy (%)")
    ax.set_title("Per-dataset test accuracy", fontsize=10)
    ax.legend(frameon=False, fontsize=9)
    ax.grid(axis="y", alpha=0.3)

    ax2 = axes[1]
    groups, labels = [], []
    for m in methods:
        a = series[m]["agg"]
        groups.append([a.get("mean_acc", np.nan) * 100,
                       a.get("mean_acc_2d") or np.nan,
                       a.get("mean_acc_3d") or np.nan])
        labels.append(m)
    groups_arr = np.array(groups, dtype=float)
    if groups_arr[:, 1].max() < 1.01:   # values were 0-1 for 2D/3D
        groups_arr[:, 1:] *= 100
    gx = np.arange(3)
    w2 = 0.8 / len(methods)
    for i, m in enumerate(methods):
        ax2.bar(gx + i * w2 - (len(methods) - 1) * w2 / 2, groups_arr[i], w2,
                label=m, color=COLORS.get(m, None))
        for xi, vi in zip(gx + i * w2 - (len(methods) - 1) * w2 / 2, groups_arr[i]):
            if not np.isnan(vi):
                ax2.text(xi, vi + 0.6, f"{vi:.1f}", ha="center", fontsize=7)
    ax2.set_xticks(gx)
    ax2.set_xticklabels(["overall", "2D", "3D"])
    ax2.set_ylabel("mean accuracy (%)")
    ax2.set_title("Overall / per domain", fontsize=10)
    ax2.grid(axis="y", alpha=0.3)

    fig.suptitle(args.title, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
