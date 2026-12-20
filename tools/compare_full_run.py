"""Compare a full 18-dataset MOSAIC run against Table 1 of the paper.

    python tools/compare_full_run.py --run ../runs/full_seed456
"""
import argparse
import json
from pathlib import Path

_ap = argparse.ArgumentParser()
_ap.add_argument("--run", default=str(Path(__file__).resolve().parents[2] / "runs" / "full_seed42"))
_args = _ap.parse_args()

RUN = Path(_args.run)
s = json.loads((RUN / "summary.json").read_text(encoding="utf-8"))
test = s["test"]
teacher = s.get("teacher_test")

# MOSAIC column of paper Table 1 (ACC, AUC)
PAPER = {
    "PathMNIST": (94.71, 99.31), "BloodMNIST": (99.05, 99.95),
    "TissueMNIST": (75.40, 95.76), "DermaMNIST": (84.67, 97.23),
    "RetinaMNIST": (82.67, 82.79), "OCTMNIST": (90.80, 99.17),
    "ChestMNIST": (94.82, 81.17), "PneumoniaMNIST": (89.21, 98.80),
    "BreastMNIST": (84.62, 91.56), "OrganAMNIST": (95.92, 99.89),
    "OrganCMNIST": (92.76, 99.68), "OrganSMNIST": (80.69, 97.55),
    "OrganMNIST3D": (83.88, 98.90), "NoduleMNIST3D": (81.08, 80.84),
    "AdrenalMNIST3D": (78.41, 80.32), "FractureMNIST3D": (45.00, 61.50),
    "VesselMNIST3D": (88.39, 79.44), "SynapseMNIST3D": (72.82, 69.48),
}

names = list(test["per_task"])
print(f"best round: {s.get('best_round')}  best val ACC: {s['best_val_acc']*100:.2f}%")
print(f"rounds run: {s.get('rounds_run')}   elapsed: {s['elapsed_min']/60:.1f} h\n")

print(f"{'dataset':16s} {'ours ACC':>9s} {'paper':>7s} {'diff':>7s} | "
      f"{'ours AUC':>9s} {'paper':>7s} {'diff':>7s}")
print("-" * 78)
for n in names:
    a, u = test["per_task"][n]["acc"] * 100, test["per_task"][n]["auc"] * 100
    pa, pu = PAPER.get(n, (float("nan"), float("nan")))
    print(f"{n:16s} {a:9.2f} {pa:7.2f} {a-pa:+7.2f} | {u:9.2f} {pu:7.2f} {u-pu:+7.2f}")

print("-" * 78)
print(f"{'mean':16s} {test['mean_acc']*100:9.2f} {84.16:7.2f} "
      f"{test['mean_acc']*100-84.16:+7.2f} | "
      f"{test['mean_auc']*100:9.2f} {89.63:7.2f} {test['mean_auc']*100-89.63:+7.2f}")
print(f"\n2D mean ACC {test['mean_acc_2d']*100:.2f} (paper 88.78) | "
      f"3D mean ACC {test['mean_acc_3d']*100:.2f} (paper 74.93)")
if teacher:
    print(f"\nEMA teacher: ACC {teacher['mean_acc']*100:.2f} AUC {teacher['mean_auc']*100:.2f} "
          f"(2D {teacher['mean_acc_2d']*100:.2f}, 3D {teacher['mean_acc_3d']*100:.2f})")
