"""Combine the four scaled runs (reconstruction x native, MOSAIC x Joint)."""
import json
from pathlib import Path

R = Path(r"D:\test-medical\runs")
RUNS = {
    "MOSAIC recon": "mosaic_w1_seed42",
    "Joint recon": "joint_w1_seed42",
    "MOSAIC native": "mosaic_native_seed42",
    "Joint native": "joint_native_seed42",
}


def load(key):
    p = R / RUNS[key] / "summary.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


print(f"{'run':16s} {'ACC':>7s} {'AUC':>7s} {'2D':>7s} {'3D':>7s}")
for label in RUNS:
    s = load(label)
    if not s:
        print(f"{label:16s} missing")
        continue
    t = s["test"]
    print(f"{label:16s} {t['mean_acc']*100:7.2f} {t['mean_auc']*100:7.2f} "
          f"{t['mean_acc_2d']*100:7.2f} {t['mean_acc_3d']*100:7.2f}")

s0 = load("MOSAIC native")
names = list(s0["test"]["per_task"])
print("\nper-dataset test ACC/AUC")
print(f"{'dataset':16s}" + "".join(f"{k:>15s}" for k in RUNS))
for n in names:
    row = f"{n:16s}"
    for label in RUNS:
        s = load(label)
        t = s["test"]["per_task"].get(n) if s else None
        row += f"{t['acc']*100:6.2f}/{t['auc']*100:6.2f} " if t else " " * 15
    print(row)
