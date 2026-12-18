"""Print a compact comparison of the runs produced by scripts/run_scaled.ps1."""
import json
import sys
from pathlib import Path

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else r"D:\test-medical\runs")


def load(p):
    p = Path(p)
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def fmt(v, scale=100.0, nd=2):
    return "  n/a " if v is None else f"{v * scale:{6}.{nd}f}"


runs = {
    "MOSAIC": load(ROOT / "mosaic_seed42" / "summary.json"),
    "Joint": load(ROOT / "joint_seed42" / "summary.json"),
    "Single": load(ROOT / "single_seed42" / "summary.json"),
}

print("\n=== overall test performance ===")
print(f"{'method':<10}{'trainable':>12}{'ACC %':>9}{'AUC %':>9}{'2D ACC':>9}{'3D ACC':>9}")
for name, d in runs.items():
    if not d:
        print(f"{name:<10}{'--':>12}")
        continue
    t = d["test"] if "test" in d else d
    if "per_task" in t:  # Trainer summary layout
        acc, auc = t["mean_acc"], t["mean_auc"]
        a2, a3 = t.get("mean_acc_2d"), t.get("mean_acc_3d")
    else:                # single-task summary layout
        acc, auc = d["mean_acc"], d["mean_auc"]
        a2, a3 = d.get("mean_acc_2d"), d.get("mean_acc_3d")
    print(f"{name:<10}{'7.39M' if name == 'MOSAIC' else ('2.02M' if name == 'Joint' else '2.02M'):>12}"
          f"{acc * 100:>9.2f}{auc * 100:>9.2f}{fmt(a2):>9}{fmt(a3):>9}")

print("\n=== per-dataset test ACC / AUC ===")
names = None
for d in runs.values():
    if d:
        src = d["test"]["per_task"] if "test" in d and "per_task" in d["test"] else d["per_task"]
        names = list(src)
        break
if names:
    header = f"{'dataset':<18}" + "".join(f"{n:>16}" for n in runs)
    print(header)
    for ds in names:
        row = f"{ds:<18}"
        for d in runs.values():
            if not d:
                row += f"{'--':>16}"
                continue
            src = d["test"]["per_task"] if "test" in d and "per_task" in d["test"] else d["per_task"]
            r = src.get(ds)
            row += f"{fmt(r['acc'] / 100 if r else None):>7}/{fmt(r['auc'] / 100 if r else None):>6}"
        print(row)
